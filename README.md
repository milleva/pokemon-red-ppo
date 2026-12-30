# Pokémon Red — Train PPO to leave the house

Use Python 3.12. This starter runs Stable-Baselines3 PPO with an MLP policy on CPU. The model succeeds when it reaches Pallet Town from inside the player's house.

## RAM map & constants
https://datacrystal.tcrf.net/wiki/Pok%C3%A9mon_Red_and_Blue/RAM_map

https://github.com/pret/pokered/blob/master/constants/map_constants.asm


## Using pyboy
- alias made for
`alias pyboy="python3 -m pyboy -w SDL2 --no-sound-emulation"`
- create a new state by pressing `Z` in game.
- start rom from state
`pyboy [rompath] -l [statepath]` e.g. `pyboy roms/pokemon.red.gb -l roms/base.state`




## 1. Install

Open a terminal in this directory.

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

**macOS** uses the same commands with the CPU-index line omitted. **Windows PowerShell** uses the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

On Windows, use `.\.venv\Scripts\python.exe` for the remaining commands if you haven't activated the virtual environment.

## 2. Make a save state

Put your English Pokémon Red (USA/Europe) ROM at `roms/pokemon_red.gb`. Reuse the bedroom state from Session 1 if you already created it. Otherwise launch PyBoy on a desktop.

```bash
python -m pyboy -w SDL2 --no-sound-emulation roms/pokemon_red.gb
```

Enter starts the game, **A** confirms, and **S** cancels. Start a new game. Once you can move around the upstairs bedroom, stand still with every menu closed and press **Z**. This creates `roms/pokemon_red.gb.state`. Press **Esc** to quit.

```bash
python probe.py roms/pokemon_red.gb --state roms/pokemon_red.gb.state
```

Check that the probe starts on map `0x26` and reports movement. If it stays in place, open `output/before.png` and rerun with `--actions` followed by a direction with open floor.

To print only the saved state's `(map_id, x, y)` after the evaluator's one-frame initialization, run:

```bash
python3 check_state.py roms/pokemon_red.gb --state roms/base.state
```

## 3. Train and evaluate

Run a short job to check the setup, then launch the first training run.

```bash
python house_ppo.py train --steps 1024 --run-dir runs/smoke
python house_ppo.py train --steps 100000
python house_ppo.py eval --image output/ppo-final.png
```

Training saves a model at `runs/house/house.zip`. Evaluation reports the number of exits in 50 random episodes and whether one greedy replay of the model exited from that same checkpoint within 128 decisions. Open `output/ppo-final.png` to see where it finished. `--state` lets you try another bedroom save state to check whether the policy can cope with a different starting tile.

The model gets four direction buttons and sees the player's floor and tile position. Training gives +0.1 for the first visit downstairs and +1 for reaching Pallet Town. Downstairs, it also gives +0.02 per tile of improvement over the episode's best Manhattan distance to either door mat, at `(2, 7)` and `(3, 7)`. The best distance starts at the initial tile for a downstairs save, or at the first downstairs tile reached from upstairs. It persists across floor changes and resets for each episode, so backtracking and revisiting tiles cannot earn the same progress reward again. Each episode has a 128-decision cap. If you change it via `--max-steps`, use the same value for training and evaluation. Steps count button pulses.

For a new training run, choose a fresh `--run-dir` and pass the same directory to `eval`. If you want to test the front-door task by itself, capture a first-floor state with `Z`, preserve it under a separate name such as `roms/first-floor.state`, and pass it with `--state` to both commands.

### General exploration reward

`general_ppo.py` gives +1 when an action first reaches a new map in the current episode, plus +0.01 when the action ends at a new `(map_id, x, y)` coordinate. The rewards add together: arriving on a new map earns +1.01. Coordinates use the raw tile position, so the same `(x, y)` on different maps counts separately. Only the position at the end of each action is counted. Moving to a previously visited coordinate earns 0. Each action whose raw `(map_id, x, y)` stays unchanged incurs a -0.01 penalty, including repeated blocked inputs; every such input still counts as a step. This detects lack of movement, so animations that finish at the same map and tile also incur the penalty. Each reset clears both histories and marks the starting map and coordinate as already visited. Histories are separate for each environment.

The general policy observes 57 numeric values. The first eight, in order, are current x, current y, current map ID, whether the first floor has been visited this episode, whether the previous action failed to move, previous x, previous y, and previous map ID. Both current and previous coordinates are clipped at `MAX_COORDS` (currently 20) and divided by that value, and both map IDs are divided by 300. The previous position is the raw position immediately before the most recent action, including blocked actions and map changes. On reset it equals the starting position.

The remaining 49 values are a local 7 × 7 collision grid, flattened row by row for the MLP. `env.collision_grid()` obtains `emulator.game_area_collision()[::2, ::2]` (9 × 10), applies `[1:-1, 1:-2]`, and marks the player at `[3, 3]`. Its numeric values are 0 for blocked terrain, 1 for walkable terrain, and 2 for the player. The observation uses float32 values bounded from 0 to 2. This is a local view of the visible terrain; NPCs are not included. Since the player is always at the center during normal overworld movement, the marker mainly helps interpret the grid rather than adding changing information.

For a text display after resetting or stepping an environment, use:

```python
display_matrix_reduced = env.collision_grid().astype(int).astype(str)
display_matrix_reduced[3, 3] = "X"
print(display_matrix_reduced)
```

The failed-move flag (the fifth value) is 0 on reset, 1 when an action leaves the raw `(map_id, x, y)` unchanged, and returns to 0 after movement or a map change. Like the no-movement penalty, it does not distinguish obstacles from animations that finish at the same map and tile. Models trained with the earlier four-, five-, or eight-value observations cannot be evaluated with this version; train a fresh model in a new run directory. Existing recorded traces still replay independently of the model.

The general policy uses the same directional button timing and 128-action episode limit as the house policy. Episodes continue after reaching Pallet Town until the action limit; `is_success` records whether Pallet Town was reached at any point in the episode. Episode reward includes coordinate bonuses, so a positive return alone does not establish that the agent left its starting map. Start a new training run with:

```bash
python general_ppo.py train --steps 100000 --run-dir runs/general-exploration
python general_ppo.py eval --run-dir runs/general-exploration
```

### Record and replay an evaluation

Add `--trace-file` to the evaluator you already use. For the downstairs checkpoint and stair landing save:

```bash
python3 house_ppo.py eval \
  --state roms/stair_landing.state \
  --run-dir runs/downstairs_landing \
  --image output/downstairs-landing-final.png \
  --trace-file output/downstairs-landing.json
```

This still runs the random baseline and saves the requested screenshot. Only the greedy PPO episode goes into the JSON. `--model` can select an explicit checkpoint instead of using `--run-dir`.

To record the stitched bedroom and downstairs evaluation with the current checkpoints:

```bash
python3 eval_house_stitched.py \
  --downstairs-model runs/downstairs_landing/house.zip \
  --trace-file output/stitched-landing.json
```

The stitched evaluator starts from `roms/base.state`, uses `runs/house/house.zip` upstairs, and switches to the selected downstairs model at the stairs. Its `--state`, `--bedroom-model`, `--downstairs-model`, `--trace` console output, and final screenshot options work as usual. Choose a fresh trace filename for each recording; existing traces are not overwritten.

Watch either JSON in a PyBoy window, or verify every decision without a window:

```bash
python3 replay_trace.py replay output/downstairs-landing.json
python3 replay_trace.py replay output/stitched-landing.json
python3 replay_trace.py replay output/downstairs-landing.json --headless
python3 replay_trace.py replay output/stitched-landing.json --headless
```

Replay needs PyBoy, the matching ROM, and the matching starting save state; it needs no PPO models. The JSON stores their paths and SHA-256 hashes, the trace and PyBoy versions, the actual ordered button events and frame counts, and the expected map and tile coordinates after each decision. It contains no ROM or save-state bytes. Paths are read relative to the working directory. If you move the assets, pass `--rom PATH` and `--state PATH` to replay; their hashes must still match. Replay stops and reports the first decision whose position differs. Existing `pyboy-input-trace-v1` JSON traces remain replayable.

Record through the evaluators above; this replaces the older `replay_trace.py record --adapter house_eval_adapter` workflow.

### See progress

```bash
python -m tensorboard.main --logdir runs
```

Open [http://localhost:6006](http://localhost:6006). For actual exits during training, check the `is_success` column in `runs/house/episodes.monitor.csv`.

### Verification

The pinned stack was installed and checked on Linux with Python 3.12.16 and CPU PyTorch. The training and evaluation commands were exercised with a small test cartridge. The recording and headless replay commands above were also verified locally with the current stitched checkpoints and the `roms/stair_landing.state` / `runs/downstairs_landing` single-model pair. Reproducing those checks requires the matching local ROM, states, and checkpoints. The [PyBoy controls](https://docs.pyboy.dk/wiki/development/getting-started), [SB3 PPO API](https://stable-baselines3.readthedocs.io/en/v2.9.2/modules/ppo.html), and [PyTorch installer](https://pytorch.org/get-started/locally/) cover the APIs and platform install options.
