"""Train and evaluate a feed-forward PPO agent for the house exit."""

import argparse
from io import BytesIO
from pathlib import Path
from statistics import median

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from pyboy import PyBoy
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from episode_trace import record_episode
from probe import (
    DIRECTIONS,
    HOUSE_1F,
    HOUSE_2F,
    PALLET_TOWN,
    advance,
    load_red_rom,
    read_position,
    tap_direction,
)


FRONT_DOOR_TILES = ((2, 7), (3, 7))


def distance_to_front_door(x: int, y: int) -> int:
    return min(abs(x - door_x) + abs(y - door_y) for door_x, door_y in FRONT_DOOR_TILES)


class HouseEnv(gym.Env):
    def __init__(self, rom: bytes, state: bytes, max_steps: int):
        super().__init__()
        self.rom = rom
        self.state = state
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(len(DIRECTIONS))
        self.observation_space = spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32)
        self.emulator = PyBoy(BytesIO(rom), window="null", sound_emulated=False)
        self.emulator.set_emulation_speed(0)

    def observation(self, map_id: int, x: int, y: int) -> np.ndarray:
        return np.array(
            [
                map_id == HOUSE_2F,
                map_id == HOUSE_1F,
                min(x, 7) / 7,
                min(y, 7) / 7,
                self.reached_first_floor,
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.emulator.load_state(BytesIO(self.state))
        advance(self.emulator, 1, render=False)
        map_id, x, y = read_position(self.emulator)
        if map_id not in (HOUSE_1F, HOUSE_2F):
            raise ValueError(f"Expected a house save state, found map 0x{map_id:02X}.")
        self.elapsed_steps = 0
        self.reached_first_floor = map_id == HOUSE_1F
        self.best_door_distance = distance_to_front_door(x, y) if map_id == HOUSE_1F else None
        return self.observation(map_id, x, y), {}

    def step(self, action):
        tap_direction(self.emulator, DIRECTIONS[int(action)], render=False)
        self.elapsed_steps += 1
        map_id, x, y = read_position(self.emulator)

        first_visit = map_id == HOUSE_1F and not self.reached_first_floor
        self.reached_first_floor |= first_visit
        success = map_id == PALLET_TOWN
        terminated = map_id not in (HOUSE_1F, HOUSE_2F)
        truncated = not terminated and self.elapsed_steps >= self.max_steps
        reward = 1.0 if success else 0.1 if first_visit else 0.0
        if map_id == HOUSE_1F:
            distance = distance_to_front_door(x, y)
            if self.best_door_distance is None:
                self.best_door_distance = distance
            elif distance < self.best_door_distance:
                reward += 0.02 * (self.best_door_distance - distance)
                self.best_door_distance = distance
        info = {
            "is_success": success,
            "reached_first_floor": self.reached_first_floor,
            "map_id": map_id,
        }
        return self.observation(map_id, x, y), reward, terminated, truncated, info

    def close(self):
        self.emulator.stop(save=False)


def train(env: HouseEnv, args: argparse.Namespace) -> None:
    check_env(env)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    monitored = Monitor(
        env,
        filename=str(args.run_dir / "episodes"),
        info_keywords=("is_success", "reached_first_floor"),
    )
    try:
        model = PPO(
            "MlpPolicy",
            monitored,
            device="cpu",
            seed=args.seed,
            n_steps=512,
            batch_size=64,
            ent_coef=0.01,
            tensorboard_log=str(args.run_dir / "tensorboard"),
            verbose=1,
        )
        model.learn(total_timesteps=args.steps)
        model.save(args.run_dir / "house")
        print(f"Saved {args.run_dir / 'house.zip'}")
    finally:
        monitored.close()


def run_episode(env: HouseEnv, choose_action) -> tuple[bool, int, int]:
    observation, _ = env.reset()
    while True:
        action = choose_action(observation)
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info["is_success"], env.elapsed_steps, info["map_id"]


def evaluate(env: HouseEnv, args: argparse.Namespace) -> None:
    model = PPO.load(args.model or args.run_dir / "house.zip", device="cpu")
    env.action_space.seed(args.seed)
    random_exit_steps = []
    for _ in range(args.random_episodes):
        success, steps, _ = run_episode(env, lambda _: env.action_space.sample())
        if success:
            random_exit_steps.append(steps)
    print(f"Random exits: {len(random_exit_steps)}/{args.random_episodes}")
    if random_exit_steps:
        print(f"Random median steps on successful exits: {median(random_exit_steps):g}")

    def greedy_action(observation: np.ndarray) -> int:
        action, _ = model.predict(observation, deterministic=True)
        return int(action.item())

    with record_episode(env, args.trace_file, args.rom, args.state) as episode:
        success, steps, map_id = run_episode(episode, greedy_action)
    result = "exited" if success else "failed to exit"
    print(f"PPO greedy replay: {result} in {steps} steps (final map 0x{map_id:02X}).")
    if args.image is not None:
        # Let any exit animation finish before capturing the final screen.
        advance(env.emulator, 60 if success else 1, render=True)
        args.image.parent.mkdir(parents=True, exist_ok=True)
        env.emulator.screen.image.save(args.image)
        print(f"Saved {args.image}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("--rom", type=Path, default=Path("roms/pokemon_red.gb"))
    parser.add_argument("--state", type=Path, default=Path("roms/base.state"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/house"))
    parser.add_argument("--steps", type=int, default=100_000, help="training decision budget")
    parser.add_argument("--max-steps", type=int, default=128, help="decision limit per episode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=Path, help="model path for eval")
    parser.add_argument("--random-episodes", type=int, default=50, help="random baseline trials")
    parser.add_argument("--image", type=Path, help="save a PNG of the end of the greedy replay")
    parser.add_argument("--trace-file", type=Path, help="write a JSON input trace of the greedy replay")
    args = parser.parse_args()
    if min(args.max_steps, args.steps, args.random_episodes) < 1:
        parser.error("--steps, --max-steps, and --random-episodes must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.mode == "train" and any(value is not None for value in (args.model, args.image, args.trace_file)):
        parser.error("--model, --image, and --trace-file are available in eval mode")

    torch.set_num_threads(1)
    try:
        rom = load_red_rom(args.rom)
        state = args.state.read_bytes()
        with HouseEnv(rom, state, args.max_steps) as env:
            if args.mode == "train":
                train(env, args)
            else:
                evaluate(env, args)
    except FileExistsError as error:
        option = "--run-dir" if args.mode == "train" else "--trace-file"
        parser.exit(1, f"Path already exists. Use a fresh {option}. Details: {error}\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"House PPO failed. {error}\n")


if __name__ == "__main__":
    main()
