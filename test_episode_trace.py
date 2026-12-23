"""Regression checks for passive recording and model-free input playback."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from episode_trace import FORMAT, WATCH, record_episode
from replay_trace import check_ram, play_events, read_asset


class FakePyBoy:
    def __init__(self):
        self.memory = {address: 0 for address in WATCH.values()}
        self.calls = []

    def button_press(self, button):
        self.calls.append(("press", button))

    def button_release(self, button):
        self.calls.append(("release", button))

    def tick(self, count=1, render=True, sound=True):
        self.calls.append(("tick", count))
        self.memory[WATCH["x"]] += count
        return True


class VariableTimingEnv:
    """Use overlapping buttons and varying ticks instead of fixed action pulses."""

    rom = b"test cartridge"
    state = b"test starting state"

    def __init__(self):
        self.emulator = FakePyBoy()

    def reset(self):
        self.emulator.memory[WATCH["x"]] = 0
        self.emulator.tick(3, render=False, sound=False)
        return 0, {}

    def step(self, action):
        if action == 0:
            self.emulator.button_press("left")
            self.emulator.tick(5, render=False, sound=False)
            self.emulator.button_press("a")
            self.emulator.tick(2, render=False, sound=False)
        else:
            self.emulator.button_release("left")
            self.emulator.tick(11, render=False, sound=False)
            self.emulator.button_release("a")
            self.emulator.tick(render=False, sound=False)
        return action, 0, action == 1, False, {"is_success": action == 1}


class EpisodeTraceTests(unittest.TestCase):
    def test_records_actual_calls_and_replays_without_a_policy(self):
        env = VariableTimingEnv()
        emulator = env.emulator
        # A previous baseline episode must not leak into the recording.
        env.reset()
        env.step(1)
        emulator.calls.clear()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            with record_episode(env, path, Path("example.gb"), Path("start.state")) as episode:
                episode.reset()
                episode.step(0)
                episode.step(1)
            self.assertIs(env.emulator, emulator)
            trace = json.loads(path.read_text())

        self.assertEqual(trace["format"], FORMAT)
        self.assertEqual(trace["rom"], {"path": "example.gb", "sha256": sha256(env.rom).hexdigest()})
        self.assertEqual(trace["state"], {"path": "start.state", "sha256": sha256(env.state).hexdigest()})
        self.assertEqual(len(trace["steps"]), 2)
        self.assertEqual(trace["result"], {"terminated": True, "truncated": False, "success": True})
        playback = FakePyBoy()
        play_events(playback, trace["initial_events"], headless=True)
        self.assertEqual(playback.memory[WATCH["x"]], trace["initial_ram"]["x"])
        for step in trace["steps"]:
            self.assertTrue(play_events(playback, step["events"], headless=True))
            self.assertEqual(playback.memory[WATCH["x"]], step["expected_ram"]["x"])
        self.assertEqual(playback.calls, emulator.calls)

    def test_no_flag_leaves_the_environment_untouched(self):
        env = VariableTimingEnv()
        emulator = env.emulator
        with record_episode(env, None, None, None) as episode:
            self.assertIs(episode, env)
            self.assertIs(env.emulator, emulator)

    def test_failure_restores_emulator_and_does_not_write_a_partial_trace(self):
        env = VariableTimingEnv()
        emulator = env.emulator
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                with record_episode(env, path, Path("example.gb"), Path("start.state")) as episode:
                    episode.reset()
                    raise RuntimeError("evaluation failed")
            self.assertFalse(path.exists())
        self.assertIs(env.emulator, emulator)

    def test_existing_trace_is_preserved(self):
        env = VariableTimingEnv()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text("existing trace")
            with self.assertRaises(FileExistsError):
                with record_episode(env, path, Path("example.gb"), Path("start.state")) as episode:
                    episode.reset()
                    episode.step(1)
            self.assertEqual(path.read_text(), "existing trace")

    def test_asset_override_requires_the_matching_bytes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "moved.state"
            path.write_bytes(b"matching state")
            entry = {"path": "old.state", "sha256": sha256(path.read_bytes()).hexdigest()}
            self.assertEqual(read_asset(entry, path, "Starting save state"), b"matching state")
            path.write_bytes(b"different state")
            with self.assertRaisesRegex(ValueError, "Starting save state differs"):
                read_asset(entry, path, "Starting save state")

    def test_position_error_identifies_the_decision(self):
        with self.assertRaisesRegex(ValueError, "Decision 4 diverged"):
            check_ram("Decision 4", {"map": 37, "x": 1, "y": 2}, {"map": 37, "x": 2, "y": 2})


if __name__ == "__main__":
    unittest.main()
