# experiments

Run every script from this folder, for example `uv run python ro_casc.py uci bi+sat+mle+lit+x`. The root README.md
lists the full reproduction sequence.

## Harness

| File | Content |
| --- | --- |
| `common.py` | case loading, the causal local-level Kalman filter of the influent, the same-day innovation, the identical feature set of the machine-learning competitors and the scores |
| `protocol.py` | the rolling-origin folds, the nested inner split, the pooled prediction cache in `results/rolling` and `ml_fold` |
| `bench_ml.py` | the search spaces and trial counts of the machine-learning learners. Its `__main__` block runs the single-split benchmark of the development phase (`results/dev_*`) |

## Runners of the manuscript results

| File | Usage | Output |
| --- | --- | --- |
| `ro_casc.py` | `ro_casc.py CASES LABELS` with labels such as `bi+sat+mle+lit+x` | `results/rolling/<case>__casc_<label>.npz/.json` |
| `ro_mech.py` | `ro_mech.py CASES kcstar,pkc,pkc_free` | `results/rolling/<case>__mech_<label>.*` |
| `ro_ml.py` | `ro_ml.py CASES ridge,svr,rf,lgbm,xgb,mlp,gp` | `results/rolling/<case>__<label>.*` |
| `ro_seq.py` | `ro_seq.py CASES [n_trials]` | `results/rolling/<case>__gru.*` |
| `ro_lc.py` | `ro_lc.py CASE N1,N2 casc,pkc_free,ridge,rf,gru` | `results/rolling/<case>__lc<N>_<label>.*` |
| `dm_test.py` | `dm_test.py rolling` or `dm_test.py test` | `results/dm_rolling.csv`, `results/dm_test.csv` |
| `final_test.py` | `final_test.py CASES LABELS` with `casc_`, `mech_`, machine-learning and `gru` labels | `results/test/<case>__<label>.npz/.json` |
| `summarize_rolling.py` | `summarize_rolling.py [case] [--folds]` | prints the pooled and per-fold scores of every cached rolling run |

Each runner skips a run whose result file exists. The JSON files store the selected hyperparameters and, for the BSC,
the fitted spectra.

The repository excludes exploratory probes and numerical caches. EXPERIMENT_LOG.md preserves their research
history, and the root README describes the runners needed to reproduce the reported experiments.
