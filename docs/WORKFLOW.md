# Working rules (one stage = one branch = a few small commits)

* `main` always passes `python -m pytest -q`.
* One branch per stage: `stage1-data`, `stage2-model`, `stage3-baselines`, ... Merge into `main` only when the
  stage's exit criterion in the roadmap is met.
* Commit after every working step (a function with its test, a script that ran). Message format:
  `stageN: what changed and why` (e.g. `stage2: add EOG encoder, params 5.3K`).
* Never commit data, caches, checkpoints or .npz files (see .gitignore). Commit small result summaries
  (JSON/CSV of metrics) under `results/`, and the exact config used for each run under `configs/`.
* Every experiment run logs: git commit hash, config file, seed, fold, start/end time, final metrics.
* Every assumption goes in `docs/ASSUMPTIONS.md` with: what is missing, the choice, why, how to revisit.
* Results are never edited by hand and never copied from the supervisor's document.
