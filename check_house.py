"""Count actual exits and compare button timings at the Pokémon Red front door."""

import argparse
import csv
from io import BytesIO
from pathlib import Path


def summarize(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as log:
        first_line = log.readline()
        if not first_line.startswith("#"):
            log.seek(0)
        rows = csv.DictReader(log)
        if not {"is_success", "reached_first_floor"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path} lacks the house trainer's episode columns.")
        episodes = downstairs = exits = 0
        for row in rows:
            episodes += 1
            downstairs += row["reached_first_floor"].strip().lower() in {"true", "1"}
            exits += row["is_success"].strip().lower() in {"true", "1"}
    print(f"Completed episodes: {episodes}")
    print(f"Reached downstairs: {downstairs}/{episodes}")
    print(f"Reached Pallet Town: {exits}/{episodes}")


def test_door(rom_path: Path, state_path: Path) -> None:
    from pyboy import PyBoy

    from probe import (
        HOLD_FRAMES,
        HOUSE_1F,
        PALLET_TOWN,
        RELEASE_FRAMES,
        advance,
        load_red_rom,
        read_position,
        tap_direction,
    )

    rom = load_red_rom(rom_path)
    state = state_path.read_bytes()
    emulator = PyBoy(BytesIO(rom), window="null", sound_emulated=False)
    emulator.set_emulation_speed(0)
    try:
        for hold in (HOLD_FRAMES, max(24, 2 * HOLD_FRAMES)):
            emulator.load_state(BytesIO(state))
            advance(emulator, 1, render=False)
            map_id, x, y = read_position(emulator)
            if map_id != HOUSE_1F or x not in (2, 3) or y != 6:
                raise ValueError(
                    "Save one tile north of the front-door mat on 1F, "
                    f"at x=2 or 3, y=6. Found map=0x{map_id:02X}, x={x}, y={y}."
                )
            print(f"Hold down for {hold} frames. Start map=0x{map_id:02X}, x={x}, y={y}.")
            for attempt in range(1, 5):
                if hold == HOLD_FRAMES:
                    tap_direction(emulator, "down", render=False)
                else:
                    emulator.button_press("down")
                    advance(emulator, hold, render=False)
                    emulator.button_release("down")
                    advance(emulator, RELEASE_FRAMES, render=False)
                map_id, x, y = read_position(emulator)
                print(f"  input {attempt}: map=0x{map_id:02X}, x={x}, y={y}")
                if map_id != HOUSE_1F:
                    break
            print(f"  {'Reached Pallet Town' if map_id == PALLET_TOWN else 'No exit'}")
    finally:
        emulator.stop(save=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("runs/house/episodes.monitor.csv"))
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"))
    parser.add_argument("--door-state", type=Path, help="PyBoy state one tile north of the mat")
    args = parser.parse_args()
    try:
        if args.log.is_file() or args.door_state is None:
            summarize(args.log)
        else:
            print(f"No episode log at {args.log}.")
        if args.door_state is not None:
            test_door(args.rom, args.door_state)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"House check failed. {error}\n")


if __name__ == "__main__":
    main()
