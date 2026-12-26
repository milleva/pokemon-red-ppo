"""Print (map_id, x, y) from a Pokémon Red save state."""

import argparse
from io import BytesIO
from pathlib import Path

from pyboy import PyBoy

from probe import advance, load_red_rom

MAP_ADDRESS = 0xD35E
Y_ADDRESS = 0xD361
X_ADDRESS = 0xD362

POKEMON_1=0xD164
POKEMON_2=0xD165
POKEMON_3=0xD166
POKEMON_4=0xD167
POKEMON_5=0xD168
POKEMON_6=0xD169

P1_LEVEL=0xD18C
P2_LEVEL=0xD1B8
P3_LEVEL=0xD1E4
P4_LEVEL=0xD210
P5_LEVEL=0xD23C
P6_LEVEL=0xD268



def print_from_ram(emulator: PyBoy, address: int) -> None:
    print(f"0x{address:04X}")
    print(f"0x{emulator.memory[address]:04X}")
    print(emulator.memory[address])


def read_ram_static(emulator: PyBoy) -> tuple[int, int, int]:
    return (
        emulator.memory[MAP_ADDRESS],
        emulator.memory[X_ADDRESS],
        emulator.memory[Y_ADDRESS],
        emulator.memory[POKEMON_1],
        emulator.memory[POKEMON_2],
        emulator.memory[P1_LEVEL],
        emulator.memory[P2_LEVEL],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path, help="English Pokémon Red (USA/Europe) ROM")
    parser.add_argument("--state", type=Path, required=True, help="PyBoy save state to inspect")
    args = parser.parse_args()

    try:
        rom = load_red_rom(args.rom)
        state = args.state.read_bytes()

        emulator = PyBoy(BytesIO(rom), window="null", sound_emulated=False)
        try:
            emulator.set_emulation_speed(0)
            emulator.load_state(BytesIO(state))
            # Match HouseEnv.reset's one-frame initialization before reading RAM.
            advance(emulator, 1, render=False)
            read_result = read_ram_static(emulator)

            print("--- wtf ---")
            for res in read_result:
                print(f"0x{res:04X}")
            print("--- wtf ---")

            print("yoyo")
            print_from_ram(emulator, POKEMON_1)
            print("yoyo")

            print(read_result)

        finally:
            emulator.stop(save=False)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"State inspection failed. {error}\n")


if __name__ == "__main__":
    main()
