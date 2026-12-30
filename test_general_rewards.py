"""Check exploration rewards and failed-move feedback without loading a ROM."""

from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np

from general_ppo import HouseEnv, calc_reward
from probe import HOUSE_1F, HOUSE_2F, PALLET_TOWN


class GeneralRewardTests(unittest.TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch("general_ppo.PyBoy"))
        patches.enter_context(patch("general_ppo.advance"))
        patches.enter_context(patch("general_ppo.tap_direction"))
        self.position = patches.enter_context(patch("general_ppo.read_position"))
        self.env = HouseEnv(b"", b"", 128)
        self.addCleanup(self.env.close)

    def reset_at(self, map_id):
        self.position.return_value = (map_id, 3, 6)
        observation, _ = self.env.reset()
        self.assertTrue(self.env.observation_space.contains(observation))
        return observation

    def step_to(self, map_id, x=3, y=6):
        position = (map_id, x, y)
        self.position.side_effect = [self.position.return_value, position]
        result = self.env.step(0)
        self.position.side_effect = None
        self.position.return_value = position
        self.assertTrue(self.env.observation_space.contains(result[0]))
        return result

    def test_map_and_coordinate_rewards_stack_without_rewarding_revisits(self):
        self.reset_at(HOUSE_2F)
        for map_id, x, reward in (
            (HOUSE_2F, 3, -0.01),  # Blocked move on the starting map.
            (HOUSE_2F, 4, 0.01),
            (HOUSE_1F, 3, 1.01),  # Same x/y on a new map earns both bonuses.
            (HOUSE_2F, 3, 0.0),
            (HOUSE_1F, 3, 0.0),
            (PALLET_TOWN, 3, 1.01),
            (0x01, 3, 1.01),
            (PALLET_TOWN, 3, 0.0),
        ):
            with self.subTest(map_id=map_id, x=x):
                self.assertAlmostEqual(self.step_to(map_id, x)[1], reward)
        _, _, terminated, truncated, info = self.step_to(0x01)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["is_success"])
        self.assertTrue(info["reached_first_floor"])

    def test_new_coordinates_use_both_axes_and_unclipped_positions(self):
        self.reset_at(HOUSE_2F)
        for x, y, reward in (
            (3, 7, 0.01),
            (3, 7, -0.01),
            (3, 6, 0.0),
            (3, 7, 0.0),
            (11, 7, 0.01),
            (12, 7, 0.01),
            (12, 8, 0.01),
            (11, 7, 0.0),
        ):
            with self.subTest(x=x, y=y):
                self.assertAlmostEqual(self.step_to(HOUSE_2F, x, y)[1], reward)

    def test_reset_clears_both_histories_and_marks_the_start_as_visited(self):
        for _ in range(2):
            self.reset_at(HOUSE_2F)
            self.assertEqual(self.env.visited_maps, {HOUSE_2F})
            self.assertEqual(self.env.visited_coordinates, {(HOUSE_2F, 3, 6)})
            self.assertAlmostEqual(self.step_to(HOUSE_2F, 4)[1], 0.01)
            self.assertAlmostEqual(self.step_to(HOUSE_1F)[1], 1.01)
            self.step_to(PALLET_TOWN)

        self.reset_at(HOUSE_1F)
        _, reward, _, _, info = self.step_to(HOUSE_1F)
        self.assertAlmostEqual(reward, -0.01)
        self.assertFalse(info["is_success"])
        self.assertAlmostEqual(self.step_to(HOUSE_2F)[1], 1.01)

    def test_each_blocked_step_is_penalized_and_counts_toward_the_limit(self):
        self.reset_at(HOUSE_2F)
        self.env.max_steps = 3
        for step in range(1, 4):
            _, reward, terminated, truncated, _ = self.step_to(HOUSE_2F)
            self.assertAlmostEqual(reward, -0.01)
            self.assertEqual(self.env.elapsed_steps, step)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 3)
        self.assertEqual(self.env.visited_maps, {HOUSE_2F})
        self.assertEqual(self.env.visited_coordinates, {(HOUSE_2F, 3, 6)})

    def test_failure_flag_tracks_the_last_action_and_clears_on_reset(self):
        observation = self.reset_at(HOUSE_2F)
        self.assertEqual(observation.shape, (8,))
        self.assertEqual(observation[4], 0.0)
        for map_id, x, y, failed in (
            (HOUSE_2F, 3, 6, 1.0),
            (HOUSE_2F, 3, 6, 1.0),
            (HOUSE_2F, 4, 6, 0.0),
            (HOUSE_2F, 3, 6, 0.0),  # Moving to a visited tile still clears the flag.
            (HOUSE_2F, 3, 6, 1.0),
            (HOUSE_1F, 3, 6, 0.0),  # A map change counts as movement.
            (HOUSE_1F, 11, 6, 0.0),
            (HOUSE_1F, 12, 6, 0.0),  # Use raw positions before clipping.
            (HOUSE_1F, 12, 7, 0.0),
            (HOUSE_1F, 12, 7, 1.0),
        ):
            with self.subTest(map_id=map_id, x=x, y=y, failed=failed):
                observation = self.step_to(map_id, x, y)[0]
                self.assertEqual(observation[4], failed)
        self.assertEqual(self.reset_at(HOUSE_2F)[4], 0.0)

    def test_previous_position_tracks_each_action_including_blocked_moves_and_warps(self):
        observation = self.reset_at(HOUSE_2F)
        np.testing.assert_allclose(observation[5:], [0.3, 0.6, HOUSE_2F / 300])
        for position, previous in (
            ((HOUSE_2F, 4, 6), [0.3, 0.6, HOUSE_2F / 300]),
            ((HOUSE_2F, 5, 6), [0.4, 0.6, HOUSE_2F / 300]),
            ((HOUSE_2F, 5, 6), [0.5, 0.6, HOUSE_2F / 300]),
            ((HOUSE_2F, 4, 6), [0.5, 0.6, HOUSE_2F / 300]),
            ((HOUSE_1F, 4, 6), [0.4, 0.6, HOUSE_2F / 300]),
            ((PALLET_TOWN, 12, 11), [0.4, 0.6, HOUSE_1F / 300]),
            ((PALLET_TOWN, 13, 12), [1.0, 1.0, PALLET_TOWN / 300]),
        ):
            with self.subTest(position=position):
                observation = self.step_to(*position)[0]
                np.testing.assert_allclose(observation[5:], previous)

    def test_reset_initializes_previous_position_to_the_new_start(self):
        self.reset_at(HOUSE_2F)
        self.step_to(HOUSE_1F, 9, 8)
        self.step_to(PALLET_TOWN, 11, 12)
        observation = self.reset_at(HOUSE_1F)
        np.testing.assert_allclose(observation[5:], [0.3, 0.6, HOUSE_1F / 300])
        np.testing.assert_allclose(observation[5:], observation[:3])
        observation = self.step_to(HOUSE_1F, 4, 6)[0]
        np.testing.assert_allclose(observation[5:], [0.3, 0.6, HOUSE_1F / 300])

    def test_reward_history_is_supplied_by_each_environment(self):
        first_history = {HOUSE_2F}
        second_history = {HOUSE_2F}
        first_coordinates = {(HOUSE_2F, 3, 6)}
        second_coordinates = {(HOUSE_2F, 3, 6)}
        self.assertAlmostEqual(
            calc_reward(HOUSE_1F, 3, 6, first_history, first_coordinates), 1.01
        )
        self.assertEqual(
            calc_reward(HOUSE_1F, 3, 6, first_history, first_coordinates), 0.0
        )
        self.assertAlmostEqual(
            calc_reward(HOUSE_1F, 3, 6, second_history, second_coordinates), 1.01
        )


if __name__ == "__main__":
    unittest.main()
