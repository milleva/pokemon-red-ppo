"""Train and evaluate a feed-forward PPO agent for general all-round gameplay."""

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


def calc_reward(
    map_id: int,
    x: int,
    y: int,
    visited_maps: set[int],
    visited_coordinates: set[tuple[int, int, int]],
) -> float:
    """Award +1 per new map and +0.01 per new coordinate in this episode."""
    reward = 0.0
    if map_id not in visited_maps:
        visited_maps.add(map_id)
        reward += 1.0
    coordinate = (map_id, x, y)
    if coordinate not in visited_coordinates:
        visited_coordinates.add(coordinate)
        reward += 0.01
    return reward

MAX_COORDS = 20

class HouseEnv(gym.Env):
    def __init__(self, rom: bytes, state: bytes, max_steps: int):
        super().__init__()
        self.rom = rom
        self.state = state
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(len(DIRECTIONS))
        self.observation_space = spaces.Box(0.0, 2.0, shape=(57,), dtype=np.float32)
        self.emulator = PyBoy(BytesIO(rom), window="null", sound_emulated=False)
        self.emulator.set_emulation_speed(0)

    def collision_grid(self) -> np.ndarray:
        """Return a 7x7 terrain grid: 0 blocked, 1 walkable, 2 player."""
        area_collision_matrix = self.emulator.game_area_collision()[::2, ::2]
        reduced = area_collision_matrix[1:-1, 1:-2].astype(np.float32)
        if reduced.shape != (7, 7):
            raise ValueError(f"Expected a 7x7 collision grid, got {reduced.shape}.")
        reduced[3, 3] = 2.0
        return reduced

    def observation(self, map_id: int, x: int, y: int) -> np.ndarray:
        previous_map_id, previous_x, previous_y = self.previous_position
        state = np.array(
            [
                min(x, MAX_COORDS) / MAX_COORDS,
                min(y, MAX_COORDS) / MAX_COORDS,
                map_id / 300,## normalize map_id to 0-1 float
                HOUSE_1F in self.visited_maps,
                self.previous_action_failed,
                min(previous_x, MAX_COORDS) / MAX_COORDS,
                min(previous_y, MAX_COORDS) / MAX_COORDS,
                previous_map_id / 300,
            ],
            dtype=np.float32,
        )
        return np.concatenate((state, self.collision_grid().ravel()))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.emulator.load_state(BytesIO(self.state))
        advance(self.emulator, 1, render=False)
        map_id, x, y = read_position(self.emulator)
        if map_id not in (HOUSE_1F, HOUSE_2F):
            raise ValueError(f"Expected a house save state, found map 0x{map_id:02X}.")
        self.elapsed_steps = 0
        self.visited_maps = {map_id}
        self.visited_coordinates = {(map_id, x, y)}
        self.previous_action_failed = False
        self.previous_position = (map_id, x, y)

        return self.observation(map_id, x, y), {}

    def step(self, action):
        self.previous_position = read_position(self.emulator)
        tap_direction(self.emulator, DIRECTIONS[int(action)], render=False)
        self.elapsed_steps += 1

        map_id, x, y = read_position(self.emulator)
        terminated = False
        truncated = not terminated and self.elapsed_steps >= self.max_steps

        reward = calc_reward(map_id, x, y, self.visited_maps, self.visited_coordinates)
        self.previous_action_failed = (map_id, x, y) == self.previous_position
        if self.previous_action_failed:
            reward -= 0.01

        info = {
            "is_success": PALLET_TOWN in self.visited_maps,
            "reached_areas_count": len(self.visited_maps),
            "reached_first_floor": HOUSE_1F in self.visited_maps,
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
        info_keywords=("is_success", "reached_first_floor", "reached_areas_count"),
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
    parser.add_argument("--max-steps", type=int, default=256, help="decision limit per episode")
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
