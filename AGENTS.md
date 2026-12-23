# AGENTS.md

## Project

Train a PPO agent from scratch to play Pokémon Red in PyBoy. The current
milestone is to start in the upstairs bedroom and exit into Pallet Town.
Use the existing PyBoy, Gymnasium, PyTorch, and Stable-Baselines3 stack
with an MLP policy. Keep explanations practical and changes small.

## Training and evaluation

- A step is one directional input, including a blocked move. Document
  changes to button timing, observations, rewards, or episode limits.
- Measure success by reaching Pallet Town (`map 0x00`). Report the starting
  save, checkpoint, and action budget with evaluation results. A successful
  downstairs run only establishes that the model can exit from that start.
- Keep the uniform-random baseline comparable by using the same starting
  save and action budget. Report the greedy replay result separately.
- Use fresh run directories for new training. Preserve existing models,
  logs, and save states unless the user explicitly asks to replace them.

## Recording and replay

- Evaluators own model selection and episode execution. The shared recorder
  captures the actual emulator inputs and timings during evaluation.
- Keep playback independent of PPO and task-specific policy selection.
  Version the trace format and preserve support for existing traces.
- In the single-model evaluator, record the greedy episode. Keep random
  baseline attempts out of that trace.
- Keep ROM and save-state bytes out of traces. Verify that playback uses
  the matching ROM and starting save, and report the first divergent step.

## Verification and docs

- Use the existing virtual environment and pinned dependencies in the README.
- For evaluator or replay changes, record a trace through the normal eval
  command and replay it headlessly. Verify the starting and final maps.
  If the ROM, save, or model is unavailable, state what was actually tested.
- Update README commands whenever CLI flags, defaults, or workflows change.
- Keep ROMs, emulator saves, model checkpoints, logs, and generated outputs
  out of version control.