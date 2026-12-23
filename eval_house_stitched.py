"""Replay the bedroom and downstairs PPO models in one emulator episode."""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO

from episode_trace import record_episode
from house_ppo import HouseEnv
from probe import (
    DIRECTIONS,
    HOUSE_1F,
    HOUSE_2F,
    MAP_NAMES,
    advance,
    load_red_rom,
    read_position,
)


def replay(env: HouseEnv, policies: dict[int, PPO], trace: bool) -> bool:
    observation, _ = env.reset()
    map_id, x, y = read_position(env.emulator)
    if map_id != HOUSE_2F:
        raise ValueError(f"Expected an upstairs bedroom save. Found map 0x{map_id:02X}.")

    print(f"Start: {MAP_NAMES[map_id]} at ({x}, {y}).")
    while True:
        action, _ = policies[map_id].predict(observation, deterministic=True)
        action_index = int(action.item())
        observation, _, terminated, truncated, info = env.step(action_index)
        next_map, x, y = read_position(env.emulator)

        if trace or next_map != map_id:
            location = MAP_NAMES.get(next_map, f"map 0x{next_map:02X}")
            print(f"Step {env.elapsed_steps}: {DIRECTIONS[action_index]} -> {location} ({x}, {y}).")

        if terminated or truncated:
            success = info["is_success"]
            if success:
                result = "exited"
            elif truncated:
                result = "hit the decision limit"
            else:
                result = "finished on an unexpected map"
            print(f"Combined replay: {result} in {env.elapsed_steps} decisions (final map 0x{next_map:02X}).")
            return success

        if next_map != map_id:
            model_name = "downstairs" if next_map == HOUSE_1F else "bedroom"
            print(f"Switching to the {model_name} model.")
        map_id = next_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"))
    parser.add_argument("--state", type=Path, default=Path("roms/base.state"))
    parser.add_argument("--bedroom-model", type=Path, default=Path("runs/house/house.zip"))
    parser.add_argument("--downstairs-model", type=Path, default=Path("runs/downstairs/house.zip"))
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--image", type=Path, default=Path("output/stitched-final.png"))
    parser.add_argument("--trace", action="store_true", help="print every direction and position")
    parser.add_argument("--trace-file", type=Path, help="write a JSON input trace of the greedy replay")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    torch.set_num_threads(1)
    try:
        rom = load_red_rom(args.rom)
        state = args.state.read_bytes()
        policies = {
            HOUSE_2F: PPO.load(args.bedroom_model, device="cpu"),
            HOUSE_1F: PPO.load(args.downstairs_model, device="cpu"),
        }
        with HouseEnv(rom, state, args.max_steps) as env:
            with record_episode(env, args.trace_file, args.rom, args.state) as episode:
                success = replay(episode, policies, args.trace)
            advance(env.emulator, 60 if success else 1, render=True)
            args.image.parent.mkdir(parents=True, exist_ok=True)
            env.emulator.screen.image.save(args.image)
            print(f"Saved {args.image}.")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Evaluation failed. {error}\n")


if __name__ == "__main__":
    main()
