# BillboardVision

## Working agreement

- Start with `git status --short --branch`. Preserve unrelated edits. Use a focused branch for changes and leave the merge to the maintainer.
- For explanations and reviews, work read-only. For implementation, explain the approach briefly, make a focused change, and report files changed, checks run, and anything unverified.
- Explain unfamiliar commands and algorithmic tradeoffs in plain English. For bugs, distinguish observed behavior from hypotheses and cite the relevant function or file.

## Local environment

- Work from the repository root. Read `.python-version`, `pyproject.toml`, and `uv.lock` before changing dependencies. The current target is Linux x86-64 with Python 3.11.
- Use `.venv/bin/python` for the existing environment. For a fresh setup use `uv sync --locked`. Keep the explicit PyTorch CUDA index and CPU TensorFlow configuration unless the task changes them.
- Use `uv lock --check` to validate the lockfile. With an existing environment, run `uv sync --locked --dry-run` and `uv pip check` to check for drift and dependency conflicts. Report failures before changing versions.

## Pipeline and data

- Read `scripts/run_pipeline.py` for initialization and `src/processing/video_process.py` for frame processing. Inspect `src/config/setting.py` for current input, weights, and device settings. Importing settings can check for a local video. Importing the launcher can start processing.
- Detection and pose use Ultralytics with PyTorch. DeepSORT uses TensorFlow compatibility APIs for appearance features. Check `src/analysis/` and `src/geometry/` for orientation and billboard calculations. Distinguish estimated attention from confirmed gaze.
- Treat local videos and weights as inputs. Keep footage, extracted frames, weights, virtual environments, and generated CSVs out of commits. Store selected benchmark summaries in `results/benchmarks/` with model, input identifier, configuration, and units.
- Run `python -m scripts.run_pipeline` from the activated environment only for an intended pipeline run. Check local assets first and preserve existing `results/csv/` outputs before a run that could overwrite them.

## Validation

- For Python changes, run `.venv/bin/python -m compileall -q src scripts` when available. This checks syntax only. Run relevant tests and report their actual results.
- For geometry changes, test synthetic points inside, outside, and on the billboard boundary. State coordinate frames and angle units. For tracking changes, check empty detections and continuity across missed frames.
- In environments without local assets or CUDA, use synthetic inputs for isolated checks and identify which end-to-end or GPU checks remain unverified.
