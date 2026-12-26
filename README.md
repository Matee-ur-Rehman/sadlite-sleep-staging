# SAD-Lite shared toolkit (Stage 0)

Two members implement SAD-Lite **independently**. What is shared and frozen, so results can be compared:

* `configs/folds.json` (made once with `scripts/make_folds.py`; sha256 goes into every result file)
* `docs/ASSUMPTIONS.md` (v1)
* `sadlite/` toolkit: metrics, per-subject statistics, calibration + conformal, result-file format
* the experiment list in the roadmap

What is NOT shared: data-preparation code, model code, training loops. Each member writes their own from the
supervisor's document. Compare data caches by checksum, and compare results with `scripts/compare_members.py`.

## Result files
Every evaluated (model, fold, seed, test subset) is one `.npz` written with `sadlite.results.save_predictions`
(raw logits at T=1, labels, subject ids, per-epoch subset index). Scoring, calibration and conformal sets are
computed from these files only, so scoring code cannot differ between members.

## Run the tests
    pip install numpy scipy pytest
    python -m pytest -q          # 28 tests, each reproduces a number or identity from the document

## Kaggle notes (check your own account; limits change)
* Put the cached arrays in a private Kaggle Dataset; load them onto the GPU once (about 195k epochs x 3000
  samples x 2 signals in float16 is about 2.3 GB) so no data loader is needed.
* A session is limited in hours and GPU time is limited per week. Log every run to a JSON line and save
  checkpoints and prediction files after every fold so a cut session loses at most one run.
