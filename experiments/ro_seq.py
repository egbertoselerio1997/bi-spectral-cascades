"""Rolling-origin benchmark of a multi-output GRU sequence model with nested hyperparameter search.

The GRU reads a window of the daily inputs (measured influent BOD forward-filled, filtered influent
level, log flow, temperature) and predicts the three stage log-concentrations jointly with a loss that
masks unmeasured stages. Hyperparameters are searched with Optuna on the inner block before each
origin, scored by the stage-mean RMSE, and the selected configuration is refit on the fold training
rows. Usage: python ro_seq.py uci,ismailia [n_trials]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import optuna
import torch

from common import fmt, ml_features
from protocol import run

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(2)
N_TRIALS = 20


def space(t):
    return {"h": t.suggest_int("h", 4, 64, log=True), "L": t.suggest_categorical("L", [16, 32, 64]),
            "lr": t.suggest_float("lr", 1e-3, 3e-2, log=True), "wd": t.suggest_float("wd", 1e-5, 1e-1, log=True),
            "epochs": t.suggest_int("epochs", 20, 150, log=True), "use_q": t.suggest_categorical("use_q", [True, False])}


def windows(case, p, fit_rows):
    f = ml_features(case)
    cols = ["lc0", "lc0_kf"] + (["lq"] if p["use_q"] else []) + (["t"] if "t" in f else [])
    Z = f[cols].to_numpy(float)
    Z = (Z - Z[fit_rows].mean(0)) / (Z[fit_rows].std(0) + 1e-9)
    L = p["L"]
    W = np.lib.stride_tricks.sliding_window_view(np.vstack([np.repeat(Z[:1], L - 1, 0), Z]), (L, Z.shape[1]))[:, 0]
    return torch.tensor(np.ascontiguousarray(W), dtype=torch.float32)


def fit_predict(case, p, fit_rows, seed=0):
    torch.manual_seed(seed)
    X = windows(case, p, fit_rows)
    Y = case.Y
    rows = fit_rows & ~np.all(np.isnan(Y), 1)
    mu, sd = np.nanmean(Y[rows], 0), np.nanstd(Y[rows], 0)
    Yn = (Y[rows] - mu) / sd
    M = torch.tensor(~np.isnan(Yn), dtype=torch.float32)
    Yt = torch.tensor(np.nan_to_num(Yn), dtype=torch.float32)
    Xm = X[torch.tensor(np.flatnonzero(rows))]

    rnn = torch.nn.GRU(X.shape[2], p["h"], batch_first=True)
    out = torch.nn.Linear(p["h"], Y.shape[1])
    params = list(rnn.parameters()) + list(out.parameters())
    opt = torch.optim.AdamW(params, lr=p["lr"], weight_decay=p["wd"])
    g = torch.Generator().manual_seed(seed)
    for _ in range(p["epochs"]):
        for idx in torch.randperm(len(Yt), generator=g).split(64):
            opt.zero_grad()
            r = (out(rnn(Xm[idx])[0][:, -1]) - Yt[idx]) * M[idx]
            loss = (r ** 2).sum() / M[idx].sum().clamp(min=1)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return out(rnn(X)[0][:, -1]).numpy() * sd + mu


def stage_mean_rmse(Y, P, rows):
    return float(np.mean([np.sqrt(np.nanmean((Y[rows, s] - P[rows, s]) ** 2)) for s in range(Y.shape[1])]))


def gru_fold(n_trials):
    def predict_fold(case, inner):
        inner_va = case.train & (case.frame.index >= inner)
        inner_tr = case.train & ~inner_va
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(lambda t: stage_mean_rmse(case.Y, fit_predict(case, space(t), inner_tr), inner_va),
                       n_trials=n_trials)
        best = study.best_params
        return fit_predict(case, space(optuna.trial.FixedTrial(best)), case.train), best

    return predict_fold


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else N_TRIALS
    for cname in sys.argv[1].split(","):
        t0 = time.time()
        sc, _ = run(cname, "gru", gru_fold(n))
        print(cname, "gru   ", fmt(sc), f"[{time.time() - t0:.0f}s]", flush=True)
