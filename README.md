# Bi-spectral cascades for stage-wise BOD soft sensing in treatment trains

This repository provides the implementation of bi-spectral cascades for stage-wise biochemical oxygen demand
(BOD) soft sensing in wastewater treatment trains, together with data acquisition scripts and reproducible
benchmark runners. Full experimental reproduction requires downloading the open datasets and rerunning the
benchmarks.

## Interpretation of the study

The benchmark predicts stage BOD5 conditional on influent BOD5 from the same sampling date. That influent result
also requires a five-day laboratory test. The experiment therefore supports retrospective reconstruction, not a
validated real-time warning system.

The later chronological blocks were excluded from cascade fitting and selection, but an earlier exploratory
nowcasting study had already evaluated these periods. Older runner names and documents call them a "sealed test".
These periods are referred to here as the final temporal test and do not constitute untouched independent confirmation.
No model settings were changed after final evaluation.

The BSC leads the development mean error on both plants and has the lowest final mean among the tested
machine-learning and sequence models. Two mechanistic models are more accurate on the Ismailia final block.
The evidence does not establish universal SOTA superiority. Sparse spectra provide effective interpretations;
unique physical identification, operational lead time and prospective generalization remain unverified.

## Model overview

The bi-spectral cascade (BSC) predicts the daily log BOD5 of every stage of a treatment train from the influent BOD5
history, the flow and the water temperature. No stage measurement of the prediction day or later enters the
prediction. The model has three parts.

1. The influent BOD is a non-negative mixture of 16 first-order reactivity classes on a fixed grid of rate constants
   (0 and 0.01 to 31.6 per day). The class k = 0 is inert material.
2. Every stage is a non-negative mixture of six completely mixed compartments on a fixed grid of reference residence
   times (0.02, 0.2, 1, 3, 10 and 30 days). The residence times scale inversely with the flow. The weights of a stage
   need not sum to one, so a stage can remove material within the day (sum below one) or release it (sum above one).
3. A saturation clock phi_s = 1 / (1 + D_s / R_s) slows every class of stage s by a common factor when the
   first-order demand D_s approaches the zero-order capacity R_s.

A causal local-level Kalman filter turns the noisy influent samples into the driver C0(t) = exp(L_t). The same-day
innovation of the influent sample enters the observation equation with one coefficient per stage. Compartment
balances use exact updates for constant daily forcing and daily-mean coupling between stages. Stage concentrations
are multilinear in both spectra for fixed saturation clocks, so block-coordinate non-negative least squares
(log-space IRLS) estimates their weights. Active-set solutions can select sparse supports without a discrete search
over the active rates, residence times or tank numbers. The capacities R_2 and R_3 are chosen by training loss with a two-cycle coordinate search over a
small grid.

| Model configuration | Code label | Content |
| --- | --- | --- |
| BSC | `casc_bi+sat+mle+lit+x` | complete model (both spectra, saturation clocks, capacities by training loss, design Arrhenius coefficient 1.05 at Ismailia, innovation term) |
| without saturation clocks | `casc_bi+mle+lit+x` | R_s = infinity |
| without same-day innovation term | `casc_bi+sat+mle+lit` | gamma_s = 0 |
| single reactivity class | `casc_bi+sat+mle+lit+x+k1` | one rate class chosen by training loss |
| single compartment per stage | `casc_bi+sat+mle+lit+x+t1` | one residence time per stage chosen by training loss |
| single class and single compartment | `casc_bi+sat+mle+lit+x+k1+t1` | both reductions |

The label grammar is defined in [experiments/ro_casc.py](experiments/ro_casc.py). `bi` selects the bi-spectral
model, `sat` the saturation clocks, `mle` the training-loss rule for the capacities, `lit` the design Arrhenius
coefficient, `x` the innovation term, and `k1` and `t1` the spectral reductions.

## Case studies and data licences

| Case | Code | Train | Record | Source | Licence | Download script |
| --- | --- | --- | --- | --- | --- | --- |
| UCI water treatment plant, Spain | `uci` | primary-settler inlet, primary effluent, final effluent (activated sludge) | 1990-01-01 to 1991-10-30, daily | UCI Machine Learning Repository, dataset 106 (Poch 1993), doi [10.24432/C5FS4C](https://doi.org/10.24432/C5FS4C) | CC BY 4.0 | `scripts/get_uci_wtp.py` |
| Ismailia sewage treatment plant, Egypt | `ismailia` | aerated lagoon, facultative pond, maturation pond | 2000-01-01 to 2008-12-31, daily | Mendeley Data, doi [10.17632/bzppxc3ddx.1](https://doi.org/10.17632/bzppxc3ddx.1) | CC BY 4.0 | `scripts/get_ismailia.py` |

The download scripts fetch the original datasets and verify their SHA-256 digests. The loaders in [src/cpt/data.py](src/cpt/data.py) screen values suspected of interpolation,
replace Ismailia temperature by a day-of-year climatology fitted on the fitting rows and discard the UCI
removal-efficiency columns, which are computed from the delayed BOD5 result. The screening is heuristic.

## Evaluation protocol

| Case | Development rows | Rolling-origin blocks | Final temporal test |
| --- | --- | --- | --- |
| UCI | 1990-01-01 to 1991-04-30 | four two-month blocks from 1990-09 to 1991-04 | 1991-05-01 to 1991-10-30 |
| Ismailia | 2000-01-01 to 2005-12-31 | the years 2002, 2003, 2004 and 2005 | 2006-01-01 to 2008-12-31 |

Each rolling fold fits on the development rows before its origin and scores the following block. Every competitor
with hyperparameters tunes them on an inner split that holds out the last block before the origin, so no fold tunes on
the rows it scores. The final temporal test refits every model on all development rows and scores the test period once. The
score is the daily log-RMSE per stage, its mean over the three stages and the mean of the weekly log-RMSE.
One-sided Diebold-Mariano tests with the Harvey-Leybourne-Newbold correction compare the BSC with every competitor.

Driver preprocessing is fitted on the outer training record and reused inside its hyperparameter search. It is not
refitted separately for inner validation. DM p-values are unadjusted and use normalized squared loss, which differs
from the mean-RMSE ranking. The earlier exposure to the final test periods is described above.

## Main results

Stage-mean daily log-RMSE of BOD5. The competitors are ridge, SVR, random forest, LightGBM, XGBoost, MLP, Gaussian
process, GRU, the dynamic k-C* tank cascade and the steady P-k-C* model with and without physical bounds.

| | UCI rolling | UCI test | Ismailia rolling | Ismailia test |
| --- | --- | --- | --- | --- |
| BSC | 0.276 | 0.2757 | 0.547 | 0.569 |
| best machine-learning or sequence model | 0.280 (GRU) | 0.2763 (ridge) | 0.558 (ridge) | 0.571 (GRU) |
| best mechanistic model | 0.282 (P-k-C* free) | 0.2753 (P-k-C*) | 0.553 (P-k-C* free) | 0.544 (k-C* cascade) |

The BSC has the lowest rolling-origin mean error on both plants. Unadjusted DM comparisons favour it at 5% against
10 of 11 competitors at UCI and 8 of 11 at Ismailia. Final mean errors are below every tested machine-learning and
sequence model, with a 0.0004 gap above P-k-C* at UCI. These rankings do not imply significance against every rival
or equivalence. The fitted spectra summarize stage pass-through and model-implied declining reactivity.

## Repository layout

```text
.
├── pyproject.toml, uv.lock, .python-version   Python 3.12 environment managed by uv
├── scripts/                  dataset download scripts
├── src/cpt/                  the BSC, the mechanistic baselines, the loaders and the numerics
├── experiments/              rolling-origin, data-efficiency and final-test runners
└── tests/                    numerical checks of the BSC and of the pass-through model
```

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/). The command `uv sync` installs the locked
  dependencies of `uv.lock`. PyTorch is installed for the GRU competitor and runs on the CPU.

## Full reproduction

Run the following commands to reproduce the experiments from a fresh clone. Timing and numerical output can vary
with platform and stochastic training.

```bash
uv sync
cd experiments
```

### Step 1. Download the source data

```bash
uv run python ../scripts/get_uci_wtp.py
uv run python ../scripts/get_ismailia.py
```

### Step 2. Rolling-origin evaluation of the BSC and its ablations

```bash
uv run python ro_casc.py uci,ismailia bi+sat+mle+lit+x,bi+mle+lit+x,bi+sat+mle+lit,bi+sat+mle+lit+x+k1,bi+sat+mle+lit+x+t1,bi+sat+mle+lit+x+k1+t1
```

### Step 3. Rolling-origin evaluation of the competitors

```bash
uv run python ro_mech.py uci,ismailia kcstar,pkc,pkc_free
uv run python ro_ml.py uci,ismailia ridge,svr,rf,lgbm,xgb,mlp,gp
uv run python ro_seq.py uci,ismailia
```

The mechanistic models are the dynamic k-C* tank cascade (`kcstar`), the steady P-k-C* model with physical bounds
(`pkc`) and without them (`pkc_free`). The machine-learning learners search their hyperparameters per stage with
Optuna TPE on the inner split of every fold (ridge 30 trials, SVR 40, random forest 40, LightGBM 60, XGBoost 60,
MLP 40, Gaussian process 15). The GRU is multi-output with a masked loss and searches 20 trials. The search spaces are
in [experiments/bench_ml.py](experiments/bench_ml.py) and [experiments/ro_seq.py](experiments/ro_seq.py).

### Step 4. Data efficiency

```bash
uv run python ro_lc.py uci 60,120 casc,pkc_free,ridge,rf,gru
uv run python ro_lc.py ismailia 365,730 casc,pkc_free,ridge,rf,gru
```

Every fold keeps the full input history but only the last N days of stage labels before the origin.

### Step 5. Diebold-Mariano tests on the rolling folds

```bash
uv run python dm_test.py rolling
```

### Step 6. Final temporal test

```bash
uv run python final_test.py uci,ismailia casc_bi+sat+mle+lit+x,casc_bi+mle+lit+x,casc_bi+sat+mle+lit,casc_bi+sat+mle+lit+x+k1,casc_bi+sat+mle+lit+x+t1,casc_bi+sat+mle+lit+x+k1+t1
uv run python final_test.py uci,ismailia mech_kcstar,mech_pkc,mech_pkc_free,ridge,svr,rf,lgbm,xgb,mlp,gp,gru
uv run python dm_test.py test
```

### Run times

One BSC fit takes about one minute at UCI and four minutes at Ismailia. The rolling-origin run of
the BSC fits four folds. The machine-learning searches take between seconds (ridge) and about twenty minutes
(Gaussian process at Ismailia) per run. The independent commands of steps 2 to 4 can run in parallel terminals.

## Tests

Run the following commands from the repository root.

```bash
uv run python tests/test_bispectral.py
uv run python tests/test_passthrough.py
```

The first file checks the multilinear path-tensor contraction against a direct simulation and the constant-forcing
compartment integrator against a fine Euler integration. It checks fixed-clock loss descent, synthetic prediction
recovery, complete monotonicity and a saturation fixed point after 40 iterations. The production eight-iteration
predictor is a finite approximation; the test does not establish unique parameter recovery. The second file checks the steady pass-through model of the earlier exploration phase.

## Citation of the data

- Poch, M., 1993. Water Treatment Plant. UCI Machine Learning Repository. https://doi.org/10.24432/C5FS4C
- Farghaly, A., Owais, M., Sattar, A., 2026. Ismailia sewage treatment plant operational monitoring dataset,
  2000-2008. Mendeley Data, V1. https://doi.org/10.17632/bzppxc3ddx.1
