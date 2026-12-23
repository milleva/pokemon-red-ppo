"""Drive PyBoy with fixed inputs and inspect Pokémon Red's navigation state."""

import argparse
from hashlib import sha1
from io import BytesIO
from pathlib import Path

from pyboy import PyBoy


RED_SHA1 = "ea9bcae617fdf159b045185467ae58b2e4a48b9a"
MAP_ADDRESS = 0xD35E
Y_ADDRESS = 0xD361
X_ADDRESS = 0xD362

PALLET_TOWN = 0x00
HOUSE_1F = 0x25
HOUSE_2F = 0x26
MAP_NAMES = {
    PALLET_TOWN: "Pallet Town",
    HOUSE_1F: "Player's house 1F",
    HOUSE_2F: "Player's house 2F",
}
DIRECTIONS = ("up", "down", "left", "right")
HOLD_FRAMES = 8
RELEASE_FRAMES = 16


def read_position(emulator: PyBoy) -> tuple[int, int, int]:
    return (
        emulator.memory[MAP_ADDRESS],
        emulator.memory[X_ADDRESS],
        emulator.memory[Y_ADDRESS],
    )


def advance(emulator: PyBoy, frames: int, *, render: bool) -> None:
    if not emulator.tick(frames, render=render, sound=False):
        raise RuntimeError("The emulator stopped before the probe finished.")


def tap_direction(emulator: PyBoy, direction: str, *, render: bool = True) -> None:
    emulator.button_press(direction)
    advance(emulator, HOLD_FRAMES, render=False)
    emulator.button_release(direction)
    advance(emulator, RELEASE_FRAMES, render=render)


def trace_from_bedroom(
    emulator: PyBoy,
    state: bytes,
    actions: list[str],
    screenshots: Path | None = None,
) -> list[tuple[int, int, int]]:
    emulator.load_state(BytesIO(state))
    # Render a fresh frame from the restored state before saving a screenshot.
    advance(emulator, 1, render=True)
    start = read_position(emulator)
    if start[0] != HOUSE_2F:
        raise ValueError(f"Expected a bedroom state (map 0x26), got 0x{start[0]:02X}.")
    trace = [start]
    if screenshots is not None:
        emulator.screen.image.save(screenshots / "before.png")

    for action in actions:
        tap_direction(emulator, action)
        trace.append(read_position(emulator))

    if screenshots is not None:
        emulator.screen.image.save(screenshots / "after.png")
    return trace


def load_red_rom(path: Path) -> bytes:
    rom = path.read_bytes()
    if sha1(rom).hexdigest() != RED_SHA1:
        raise ValueError("ROM checksum differs from the supported English Red release.")
    return rom


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path, help="English Pokémon Red (USA/Europe) ROM")
    parser.add_argument("--state", type=Path, help="PyBoy bedroom save state")
    parser.add_argument("--actions", nargs="+", choices=DIRECTIONS)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    if args.actions and args.state is None:
        parser.error("--actions requires --state")

    try:
        rom = load_red_rom(args.rom)
        state = args.state.read_bytes() if args.state is not None else None
        actions = args.actions or ["up", "left", "down", "right"]
        args.output.mkdir(parents=True, exist_ok=True)

        # A binary stream isolates the probe from saves next to the ROM file.
        emulator = PyBoy(BytesIO(rom), window="null", sound_emulated=False)
        try:
            emulator.set_emulation_speed(0)
            if state is None:
                advance(emulator, 240, render=True)
                output = args.output / "boot.png"
                emulator.screen.image.save(output)
                print(f"Booted {emulator.cartridge_title!r}. Saved {output}.")
                return

            first = trace_from_bedroom(emulator, state, actions, args.output)
            replay = trace_from_bedroom(emulator, state, actions)
            for label, (map_id, x, y) in zip(["reset", *actions], first, strict=True):
                name = MAP_NAMES.get(map_id, "Other map")
                print(f"{label:>5}  map=0x{map_id:02X}  x={x}  y={y}  {name}")

            if first != replay:
                raise RuntimeError(f"RAM trace changed after reset. Replay: {replay}")
            if all(position == first[0] for position in first):
                raise RuntimeError(
                    "The trace replayed but the player stayed in place. "
                    "Try a clear direction or capture a state with all menus closed."
                )
            print("Movement confirmed. Reloading the state reproduced the full RAM trace.")
            print(f"Saved before.png and after.png in {args.output}.")
        finally:
            emulator.stop(save=False)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Probe failed. {error}\n")


if __name__ == "__main__":
    main()
