"""Check episode-wide downstairs progress rewards without loading a ROM."""

from contextlib import ExitStack
import unittest
from unittest.mock import patch

from house_ppo import HouseEnv
from probe import HOUSE_1F, HOUSE_2F, PALLET_TOWN


class HouseRewardTests(unittest.TestCase):
    def setUp(self):
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch("house_ppo.PyBoy"))
        patches.enter_context(patch("house_ppo.advance"))
        patches.enter_context(patch("house_ppo.tap_direction"))
        self.position = patches.enter_context(patch("house_ppo.read_position"))
        self.env = HouseEnv(b"", b"", 128)
        self.addCleanup(self.env.close)

    def reset_at(self, map_id, x, y):
        self.position.return_value = (map_id, x, y)
        self.env.reset()

    def step_to(self, map_id, x, y):
        self.position.return_value = (map_id, x, y)
        return self.env.step(0)

    def test_only_new_best_distances_earn_reward_including_multi_tile_moves(self):
        self.reset_at(HOUSE_1F, 7, 1)
        for tile, expected in (
            ((7, 1), 0.0),
            ((7, 2), 0.02),
            ((7, 1), 0.0),
            ((7, 2), 0.0),
            ((6, 2), 0.02),
            ((3, 3), 0.08),
        ):
            with self.subTest(tile=tile, expected=expected):
                self.assertAlmostEqual(self.step_to(HOUSE_1F, *tile)[1], expected)

    def test_first_arrival_initializes_distance_and_floor_changes_keep_the_best(self):
        self.reset_at(HOUSE_2F, 3, 6)
        for position, expected in (
            ((HOUSE_2F, 4, 6), 0.0),
            ((HOUSE_1F, 7, 1), 0.1),
            ((HOUSE_1F, 7, 2), 0.02),
            ((HOUSE_2F, 7, 1), 0.0),
            ((HOUSE_1F, 7, 1), 0.0),
            ((HOUSE_1F, 7, 2), 0.0),
            ((HOUSE_1F, 7, 3), 0.02),
        ):
            with self.subTest(position=position, expected=expected):
                self.assertAlmostEqual(self.step_to(*position)[1], expected)

    def test_either_door_mat_is_a_goal_and_exit_reward_is_preserved(self):
        for start_x, door_x, other_door_x in ((1, 2, 3), (4, 3, 2)):
            with self.subTest(door_x=door_x):
                self.reset_at(HOUSE_1F, start_x, 7)
                self.assertAlmostEqual(self.step_to(HOUSE_1F, door_x, 7)[1], 0.02)
                self.assertEqual(self.step_to(HOUSE_1F, other_door_x, 7)[1], 0.0)
                _, reward, terminated, truncated, info = self.step_to(PALLET_TOWN, 3, 7)
                self.assertEqual(reward, 1.0)
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertTrue(info["is_success"])

    def test_each_reset_starts_a_fresh_best_distance(self):
        for _ in range(2):
            self.reset_at(HOUSE_1F, 7, 1)
            self.assertAlmostEqual(self.step_to(HOUSE_1F, 7, 2)[1], 0.02)

        self.reset_at(HOUSE_2F, 3, 6)
        self.assertAlmostEqual(self.step_to(HOUSE_1F, 7, 1)[1], 0.1)
        self.assertAlmostEqual(self.step_to(HOUSE_1F, 7, 2)[1], 0.02)


if __name__ == "__main__":
    unittest.main()
