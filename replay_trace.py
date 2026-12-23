"""Replay local PyBoy evaluation traces without loading any PPO models."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

from pyboy import PyBoy

from episode_trace import FORMAT, LEGACY_FORMAT, snapshot


def read_asset(entry: dict, override: Path | None, label: str) -> bytes:
    path = override or Path(entry["path"])
    data = path.read_bytes()
    expected = entry.get("sha256")
    if expected is not None and sha256(data).hexdigest() != expected:
        raise ValueError(f"{label} differs from the file used to record the trace. Path {path}")
    return data


def check_ram(step: str, actual: dict, expected: dict) -> None:
    if actual != expected:
        raise ValueError(f"{step} diverged. Expected {expected}, got {actual}.")


def advance(emulator: PyBoy, frames: int, *, headless: bool) -> bool:
    if frames < 0:
        raise ValueError("Frame counts must be non-negative.")
    if frames == 0:
        return True
    if headless:
        return emulator.tick(frames, render=False, sound=False)
    for _ in range(frames):
        if not emulator.tick(1, render=True, sound=False):
            return False
    return True


def play_step(emulator: PyBoy, step: dict, *, headless: bool) -> bool:
    """Play the fixed pulse layout used by v1 traces."""
    buttons = step["buttons"]
    for button in buttons:
        emulator.button_press(button)
    if not advance(emulator, step["hold_frames"], headless=headless):
        return False

    for button in buttons:
        emulator.button_release(button)
    return advance(emulator, step["release_frames"], headless=headless)


def play_events(emulator: PyBoy, events: list[dict], *, headless: bool) -> bool:
    for event in events:
        kind = event["type"]
        if kind == "button_press":
            emulator.button_press(event["button"])
        elif kind == "button_release":
            emulator.button_release(event["button"])
        elif kind == "tick":
            if not advance(emulator, event["frames"], headless=headless):
                return False
        else:
            raise ValueError(f"Unknown input event type {kind!r}.")
    return True


def replay(args: argparse.Namespace) -> None:
    trace = json.loads(args.trace_file.read_text(encoding="utf-8"))
    if trace.get("format") not in (FORMAT, LEGACY_FORMAT):
        raise ValueError(f"Expected trace format {FORMAT} or {LEGACY_FORMAT}.")
    steps = trace["steps"]
    if args.save_step is not None and args.save_step > len(steps):
        raise ValueError(f"Trace contains only {len(steps)} steps.")
    count = min(args.until, len(steps)) if args.until is not None else len(steps)
    if args.save_step is not None and args.save_step > count:
        raise ValueError("--save-step must be at or before --until.")
    rom = read_asset(trace["rom"], args.rom, "ROM")
    state = read_asset(trace["state"], args.state, "Starting save state")
    installed = version("pyboy")
    if trace.get("pyboy") != installed:
        print(f"Trace lists PyBoy {trace.get('pyboy')}. This environment uses {installed}.")

    emulator = PyBoy(BytesIO(rom), window="null" if args.headless else "SDL2", sound_emulated=False)
    try:
        emulator.set_emulation_speed(0 if args.headless else 1)
        emulator.load_state(BytesIO(state))
        if trace["format"] == LEGACY_FORMAT:
            if not advance(emulator, trace["warmup_frames"], headless=args.headless):
                return
        elif not play_events(emulator, trace["initial_events"], headless=args.headless):
            return
        current = snapshot(emulator, trace["watch"])
        check_ram("Start", current, trace["initial_ram"])

        for index, step in enumerate(steps[:count], start=1):
            if trace["format"] == LEGACY_FORMAT:
                playing = play_step(emulator, step, headless=args.headless)
            else:
                playing = play_events(emulator, step["events"], headless=args.headless)
            if not playing:
                return
            current = snapshot(emulator, trace["watch"])
            check_ram(f"Decision {index}", current, step["expected_ram"])
            if index == args.save_step:
                args.save_state.parent.mkdir(parents=True, exist_ok=True)
                with args.save_state.open("xb") as file:
                    emulator.save_state(file)
                print(f"Saved step {index} to {args.save_state}.")

        print(f"Verified {count} decisions. Final RAM: {current}")
        if not args.headless:
            advance(emulator, 120, headless=False)
    finally:
        emulator.stop(save=False)


def positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    replay_parser = modes.add_parser("replay")
    replay_parser.add_argument("trace_file", type=Path)
    replay_parser.add_argument("--rom", type=Path)
    replay_parser.add_argument("--state", type=Path)
    replay_parser.add_argument("--headless", action="store_true")
    replay_parser.add_argument("--until", type=positive)
    replay_parser.add_argument("--save-step", type=positive)
    replay_parser.add_argument("--save-state", type=Path)
    args = parser.parse_args()
    if (args.save_step is None) != (args.save_state is None):
        parser.error("--save-step and --save-state must be used together")

    try:
        replay(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Trace failed. {error}\n")


if __name__ == "__main__":
    main()
