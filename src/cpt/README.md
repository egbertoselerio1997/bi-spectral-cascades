# src/cpt

The package `cpt` holds the models and the numerics. The experiment harness adds `src` to the import path, so no
installation step is needed.

| Module | Content |
| --- | --- |
| `bispectral.py` | the bi-spectral cascade (`BiConfig`, `BiSpectralCascade`). Exact daily compartment integration, saturation clocks, block-coordinate log-space IRLS NNLS for the reactivity spectrum `w` and the residence-time spectra `a_s`, least-squares innovation coefficients, steady pass-through and surviving spectra |
| `dynamics.py` | Numba kernels for the exact daily integration of completely mixed compartments under time-varying flow and temperature |
| `mechanistic.py` | the design-practice baselines, the dynamic k-C* tank cascade and the steady P-k-C* model, fitted by log-space nonlinear least squares with variable projection of the innovation coefficients |
| `data.py` | leakage-aware loaders of both case studies, the removal of interpolated values and the sealed test starts |
| `metrics.py` | NaN-aware scores |
| `model.py` | the saturating single-spectrum cascade of the development phase (sections 1 to 5 of EXPERIMENT_LOG.md). `ro_casc.py` still uses it for the `casc_lin`, `casc_sat` and `casc_x` labels and for the rate grid `K_GRID` |
| `passthrough.py` | the steady completely monotone pass-through model of the exploration phase, kept with its tests |

## Main interface

```python
from cpt.bispectral import BiConfig, BiSpectralCascade

cfg = BiConfig(theta=1.05, capacity=(float("inf"), 160.0, 80.0))
model = BiSpectralCascade(cfg, q_ref).fit(c0, q, temp, Y, train_mask, X=innovation)
log_pred = model.predict_log(c0, q, temp, X=innovation)
```

`c0` is the filtered influent level, `q` the daily flow, `temp` the daily temperature, `Y` the matrix of stage log
BOD5 with NaN for missing days and `train_mask` the boolean rows used for fitting. `experiments/common.py` builds all
of them for both case studies.

The compartment update is exact under constant daily forcing; coupling through upstream daily means is an
approximation. Spectral estimation is multilinear only for fixed clocks. The eight-iteration predictor does not
use a convergence tolerance. The data loaders apply retrospective interpolation screening, and the task conditions
on same-day laboratory-dated influent BOD5 rather than demonstrating real-time availability.
