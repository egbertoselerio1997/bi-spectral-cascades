"""Shared experiment harness. Case loading, splits, identical inputs for all models, and scoring."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cpt import data  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
BURN_IN = 60
COMP = {"ismailia": ("TSS_0", "VSS_0"), "uci": ("COD_0", "SS_0", "VSS_0")}


@dataclass
class Case:
    name: str
    frame: pd.DataFrame        # daily calendar frame
    c0: np.ndarray             # gap-free influent BOD (mg/L)
    q: np.ndarray              # gap-free flow (m3/d)
    temp: np.ndarray           # temperature driver (degC), climatological at Ismailia
    temp_raw: np.ndarray       # measured temperature, interpolated
    Y: np.ndarray              # log stage BOD (n, 3), NaN where missing
    train: np.ndarray          # boolean rows used for fitting
    valid: np.ndarray          # boolean rows used for scoring during development
    test: np.ndarray           # boolean reserved rows (empty in development mode)
    q_ref: float
    has_temp: bool
    lc0_raw: np.ndarray = None # measured log influent BOD with gaps
    innov: np.ndarray = None   # (n, 1) same-day influent innovation, zero on unsampled days
    comp: dict = None          # causal levels of influent composition measurements (mg/L)


def _climatology(t: pd.Series, fit_rows: np.ndarray) -> np.ndarray:
    doy = t.index.day_of_year
    clim = t[fit_rows].groupby(doy[fit_rows]).mean().reindex(range(1, 367))
    clim = pd.concat([clim, clim, clim]).rolling(15, center=True, min_periods=1).mean().iloc[366:732]
    clim.index = range(1, 367)
    return clim.loc[doy].to_numpy()


def local_level(y: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Causal local-level Kalman filter of a gappy log series with variances fitted by maximum likelihood.

    The measured influent carries laboratory noise that is not shared with the stage samples. The
    filtered level is the best causal estimate of the true influent and never uses future values.
    """
    from scipy.optimize import minimize

    def run(lq, lr, rows=None):
        qv, rv = np.exp(lq), np.exp(lr)
        first = np.flatnonzero(~np.isnan(y))[0]
        lev, P, ll = y[first], rv, 0.0
        out = np.full(y.size, np.nan)
        innov = np.zeros(y.size)
        for t in range(y.size):
            P += qv
            if not np.isnan(y[t]):
                F = P + rv
                v = y[t] - lev
                innov[t] = v
                if rows is None or rows[t]:
                    ll += np.log(F) + v * v / F
                K = P / F
                lev += K * v
                P *= 1 - K
            out[t] = lev
        return out, ll, innov

    res = minimize(lambda p: run(p[0], p[1], fit_rows)[1], np.log([0.003, 0.03]), method="Nelder-Mead")
    level, _, innov = run(*res.x)
    return level, innov


def load_case(name: str, final: bool = False, fit_end=None, eval_end=None) -> Case:
    """Development mode fits on the training block and scores the validation block.

    Final mode fits on the whole development block and scores the reserved test block. A rolling-origin
    fold passes fit_end and eval_end, which fit on the development rows before fit_end and score the
    development rows in [fit_end, eval_end).
    """
    d = data.LOADERS[name]()
    t_test, t_val = data.TEST_START[name], data.VALID_START[name]
    if not final:
        d = d[d.index < t_test]
    if fit_end is not None:
        fit_end = pd.Timestamp(fit_end)
        eval_end = pd.Timestamp(eval_end)
    else:
        fit_end = t_test if final else t_val
        eval_end = t_test
    idx = np.arange(len(d))
    train = (d.index < fit_end) & (idx >= BURN_IN)
    valid = (d.index >= fit_end) & (d.index < eval_end) if not final else np.zeros(len(d), bool)
    test = d.index >= t_test
    lc0 = np.log(d["BOD_0"].to_numpy(float))
    level, innov = local_level(lc0, d.index < fit_end)
    c0 = np.exp(level)
    q = d["Q"].ffill().bfill().to_numpy()
    if "T" in d:
        traw = d["T"].ffill().bfill()
        temp = _climatology(traw, d.index < fit_end)
        has_temp = True
    else:
        traw = pd.Series(20.0, index=d.index)
        temp = traw.to_numpy()
        has_temp = False
    Y = np.log(d[["BOD_1", "BOD_2", "BOD_3"]].to_numpy(float))
    comp = {}
    for col in COMP[name]:
        v = d[col] if col in d else d["SS_0"] * d["VSSp_0"] / 100.0
        comp[col] = np.exp(local_level(np.log(v.where(v > 0).to_numpy(float)), d.index < fit_end)[0])
    return Case(name, d, c0, q, temp, traw.to_numpy(), Y, train, valid, test,
                float(np.mean(q[d.index < fit_end])), has_temp, lc0, innov[:, None], comp)


def ml_features(case: Case, spans=(2, 4, 8, 16, 32, 64)) -> pd.DataFrame:
    """Causal exponentially weighted histories of the same inputs the cascade receives."""
    f = pd.DataFrame(index=case.frame.index)
    lc0 = pd.Series(case.lc0_raw, index=f.index).ffill().bfill()
    lq = pd.Series(np.log(case.q), index=f.index)
    t = pd.Series(case.temp, index=f.index)
    f["lc0"], f["lc0_kf"], f["lq"] = lc0, np.log(case.c0), lq
    for sp in spans:
        f[f"lc0_e{sp}"] = lc0.ewm(span=sp).mean()
        f[f"lq_e{sp}"] = lq.ewm(span=sp).mean()
    if case.has_temp:
        f["t"] = t
        for sp in (8, 32):
            f[f"t_e{sp}"] = t.ewm(span=sp).mean()
    return f


def scores(case: Case, P: np.ndarray, rows: np.ndarray) -> dict:
    """Daily and weekly-mean log-RMSE per stage on the scored rows."""
    out = {}
    week = case.frame.index.to_period("W")
    for s in range(3):
        m = rows & ~np.isnan(case.Y[:, s]) & np.isfinite(P[:, s])
        e = case.Y[m, s] - P[m, s]
        out[f"day{s + 1}"] = float(np.sqrt(np.mean(e ** 2)))
        f = pd.DataFrame({"y": case.Y[m, s], "p": P[m, s], "w": week[m]})
        a = f.groupby("w").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
        a = a[a.n >= (4 if case.name == "ismailia" else 2)]
        out[f"wk{s + 1}"] = float(np.sqrt(np.mean((a.y - a.p) ** 2)))
    return out


def fmt(sc: dict) -> str:
    return ("day " + " ".join(f"{sc[f'day{s}']:.3f}" for s in (1, 2, 3)) + " | wk "
            + " ".join(f"{sc[f'wk{s}']:.3f}" for s in (1, 2, 3)))
