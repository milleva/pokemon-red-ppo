# Local evaluation replay

Copy the two Python files and the example JSON into your Pokémon Red project alongside `probe.py` and `house_ppo.py`. Use the same virtual environment.

## Watch the supplied trace and capture its landing

```bash
python replay_trace.py replay stitched-trace.json --until 24 \
  --save-step 9 --save-state roms/stair-landing.state
```

Omit `--until 24` to watch all 128 decisions. Add `--headless` to check the trace without opening a window. The supplied JSON was converted from the pasted console trace, so it checks RAM positions and uses the original 8/16 frame timings. New recordings also check both file hashes.

## Record and watch a new evaluation

```bash
python replay_trace.py record output/stitched-eval.json --adapter house_eval_adapter
python replay_trace.py replay output/stitched-eval.json
```

The house adapter uses the original bedroom and downstairs model paths by default. To record a single model, give its checkpoint and starting state.

```bash
python replay_trace.py record output/downstairs-eval.json --adapter house_eval_adapter \
  --model runs/downstairs/house.zip --state roms/downstairs.state
python replay_trace.py replay output/downstairs-eval.json
```

Each recording stores one greedy episode, the ROM and state paths and hashes, the PyBoy version, the button inputs and frame timings, and the watched RAM values. The ROM and state are separate files. Keep them with the JSON, and use `--rom` and `--state` if you move them. The playback command can run with PyBoy alone. Use a fresh output filename for each recording or exported state.

## Add a different PyBoy evaluation

An adapter supplies `DEFAULT_ROM`, `DEFAULT_STATE`, `WARMUP_FRAMES` (frames ticked in reset after restoring the state), and `WATCH` (the RAM addresses to verify). It implements `open_evaluation(rom, state, model_path, max_steps)` as a context manager yielding a Gymnasium-style environment with an `emulator` attribute and a `choose(observation, watched_ram)` callable. `encode_action(action)` declares the buttons, hold frames, and release frames that the environment actually executed. Use the same record and replay commands with the new adapter module.
