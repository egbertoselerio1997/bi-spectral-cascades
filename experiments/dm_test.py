"""Diebold-Mariano tests of the final cascade against every competitor on the pooled rolling folds.

The loss is the squared daily log error. The per-stage test uses that loss directly. The pooled test
divides each stage's loss differential by the stage's mean squared error of the two models, averages the
scaled differentials over the observed stages of each day, and so weights the three stages equally as in
the stage-mean RMSE. The long-run variance is Newey-West with a Bartlett kernel and the
Harvey-Leybourne-Newbold small-sample correction is applied. One-sided p-values test whether the cascade
has the lower expected loss. Usage: python dm_test.py [rolling|test]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS
from protocol import RO_DIR, pooled

FINAL = "casc_bi+sat+mle+lit+x"
RIVALS = ["ridge", "svr", "gp", "mlp", "rf", "lgbm", "xgb", "gru", "mech_kcstar", "mech_pkc", "mech_pkc_free"]


def dm(d: np.ndarray) -> tuple[float, float]:
    """HLN-corrected DM statistic and one-sided p-value for H1 E[d] < 0."""
    d = d[np.isfinite(d)]
    T = d.size
    L = int(np.ceil(T ** (1 / 3)))
    u = d - d.mean()
    lrv = u @ u / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (u[k:] @ u[:-k]) / T
    stat = d.mean() / np.sqrt(lrv / T) * np.sqrt((T - 1) / T)
    return float(stat), float(stats.t.cdf(stat, df=T - 1))


def table(case: str, folder, rows: np.ndarray, Y: np.ndarray) -> pd.DataFrame:
    PA = np.load(folder / f"{case}__{FINAL}.npz")["P"]
    out = []
    for r in RIVALS:
        f = folder / f"{case}__{r}.npz"
        if not f.exists():
            continue
        PB = np.load(f)["P"]
        D = np.full(Y.shape, np.nan)
        rec = {"case": case, "rival": r}
        for s in range(3):
            m = rows & ~np.isnan(Y[:, s]) & np.isfinite(PA[:, s]) & np.isfinite(PB[:, s])
            ea, eb = (Y[m, s] - PA[m, s]) ** 2, (Y[m, s] - PB[m, s]) ** 2
            rec[f"stat{s + 1}"], rec[f"p{s + 1}"] = dm(ea - eb)
            D[m, s] = (ea - eb) / (0.5 * (ea.mean() + eb.mean()))
        obs = rows & np.isfinite(D).any(axis=1)
        rec["stat_pooled"], rec["p_pooled"] = dm(np.nanmean(D[obs], axis=1))
        out.append(rec)
    return pd.DataFrame(out)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "rolling"
    frames = []
    for case in ("uci", "ismailia"):
        if mode == "rolling":
            full, rows = pooled(case)
            frames.append(table(case, RO_DIR, rows, full.Y))
        else:
            from final_test import TEST_DIR, test_case
            full = test_case(case)
            frames.append(table(case, TEST_DIR, full.valid, full.Y))
    res = pd.concat(frames, ignore_index=True)
    res.to_csv(RESULTS / f"dm_{mode}.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(res.to_string(index=False))
