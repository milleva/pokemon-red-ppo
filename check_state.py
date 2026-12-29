"""Print (map_id, x, y) from a Pokémon Red save state."""

import argparse
from io import BytesIO
from pathlib import Path

from pyboy import PyBoy

from probe import advance, load_red_rom

from constants.addresses import *

MAP_ADDRESS = 0xD35E
Y_ADDRESS = 0xD361
X_ADDRESS = 0xD362

BATTLE_TURNS=0xCCD5

def print_const(emulator: PyBoy, const: any) -> None:
    name = const.get("name")
    address = const.get("address")
    value = emulator.memory[address]
    print(f"'{name}' (0x{address:04X}) = 0x{value:04X}")

def print_from_ram(emulator: PyBoy, address: int) -> None:
    print(f"0x{address:04X}")
    print(f"0x{emulator.memory[address]:04X}")
    print(emulator.memory[address])


def read_ram_static(emulator: PyBoy) -> tuple[int, int, int]:
    return (
        emulator.memory[MAP_ADDRESS],
        emulator.memory[X_ADDRESS],
        emulator.memory[Y_ADDRESS],
        emulator.memory[BATTLE_TURNS],
        #emulator.memory[POKEMON_2],
        #emulator.memory[P1_LEVEL],
        #emulator.memory[P2_LEVEL],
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

            print("-yoyo-")
            #print_from_ram(emulator, POKEMON_1.get("address"))
            def pc(shit: any):
                print_const(emulator, shit)

            pc(POKEMON_1)
            pc(P1_LEVEL)
            print("-yoyo-")

            print(read_result)

        finally:
            emulator.stop(save=False)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"State inspection failed. {error}\n")


if __name__ == "__main__":
    main()
