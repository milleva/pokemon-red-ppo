"""Observe an evaluator's PyBoy calls without choosing actions or timing them."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json

from probe import MAP_ADDRESS, X_ADDRESS, Y_ADDRESS


FORMAT = "pyboy-input-trace-v2"
LEGACY_FORMAT = "pyboy-input-trace-v1"
WATCH = {"map": MAP_ADDRESS, "x": X_ADDRESS, "y": Y_ADDRESS}


def snapshot(emulator, addresses: dict[str, int]) -> dict[str, int]:
    return {name: emulator.memory[address] for name, address in addresses.items()}


class ObservedPyBoy:
    """Forward emulator calls and retain the inputs that were actually issued."""

    def __init__(self, emulator):
        self.emulator = emulator
        self.events = []

    def __getattr__(self, name):
        return getattr(self.emulator, name)

    def button_press(self, button):
        result = self.emulator.button_press(button)
        self.events.append({"type": "button_press", "button": button})
        return result

    def button_release(self, button):
        result = self.emulator.button_release(button)
        self.events.append({"type": "button_release", "button": button})
        return result

    def tick(self, count=1, render=True, sound=True):
        result = self.emulator.tick(count, render=render, sound=sound)
        self.events.append({"type": "tick", "frames": count})
        return result

    def take_events(self):
        events, self.events = self.events, []
        return events


class EpisodeRecorder:
    """An environment view that records reset and decision boundaries."""

    def __init__(self, env, emulator, rom_path, state_path):
        self.env = env
        self.emulator = emulator
        self.trace = {
            "format": FORMAT,
            "pyboy": version("pyboy"),
            "rom": {"path": str(rom_path), "sha256": sha256(env.rom).hexdigest()},
            "state": {"path": str(state_path), "sha256": sha256(env.state).hexdigest()},
            "watch": WATCH,
            "steps": [],
        }

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.trace["initial_events"] = self.emulator.take_events()
        self.trace["initial_ram"] = snapshot(self.emulator, WATCH)
        self.trace["steps"] = []
        return result

    def step(self, action):
        result = self.env.step(action)
        self.trace["steps"].append({
            "events": self.emulator.take_events(),
            "expected_ram": snapshot(self.emulator, WATCH),
        })
        _, _, terminated, truncated, info = result
        self.trace["result"] = {
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "success": bool(info["is_success"]),
        }
        return result


@contextmanager
def record_episode(env, trace_file, rom_path, state_path):
    """Optionally record just the episode run inside this context."""
    if trace_file is None:
        yield env
        return

    emulator = env.emulator
    observed = ObservedPyBoy(emulator)
    recorder = EpisodeRecorder(env, observed, rom_path, state_path)
    env.emulator = observed
    try:
        yield recorder
    finally:
        env.emulator = emulator

    trace_file.parent.mkdir(parents=True, exist_ok=True)
    with trace_file.open("x", encoding="utf-8") as file:
        json.dump(recorder.trace, file, indent=2)
        file.write("\n")
