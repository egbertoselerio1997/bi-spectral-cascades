"""Rolling-origin development protocol shared by every model.

Each fold fits on the development rows before its origin and scores the following block. Machine-
learning hyperparameters are searched with an inner split that holds out the last block before the
origin, so no fold ever tunes on the rows it scores. Predictions of all folds are pooled into one
array whose scored rows are the union of the fold blocks.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import optuna
import pandas as pd

from common import RESULTS, load_case, ml_features, scores

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

FOLDS = {
    "ismailia": [("2002-01-01", "2003-01-01", "2001-01-01"), ("2003-01-01", "2004-01-01", "2002-01-01"),
                 ("2004-01-01", "2005-01-01", "2003-01-01"), ("2005-01-01", "2006-01-01", "2004-01-01")],
    "uci": [("1990-09-01", "1990-11-01", "1990-07-01"), ("1990-11-01", "1991-01-01", "1990-09-01"),
            ("1991-01-01", "1991-03-01", "1990-11-01"), ("1991-03-01", "1991-05-01", "1991-01-01")],
}
RO_DIR = RESULTS / "rolling"
RO_DIR.mkdir(exist_ok=True)


def fold_cases(name):
    """Yield (k, case, inner_start) for the rolling-origin folds of one case study."""
    for k, (fit_end, eval_end, inner) in enumerate(FOLDS[name]):
        yield k, load_case(name, fit_end=fit_end, eval_end=eval_end), pd.Timestamp(inner)


def pooled(name):
    """Full development case and the union of the scored fold rows."""
    full = load_case(name)
    rows = np.zeros(len(full.frame), bool)
    for fit_end, eval_end, _ in FOLDS[name]:
        rows |= (full.frame.index >= fit_end) & (full.frame.index < eval_end)
    return full, rows


def run(name, label, predict_fold, overwrite=False):
    """Run predict_fold(case, inner_start) -> (P, info) on every fold, cache and return pooled scores."""
    path = RO_DIR / f"{name}__{label}.npz"
    full, rows = pooled(name)
    if path.exists() and not overwrite:
        P = np.load(path)["P"]
    else:
        P = np.full(full.Y.shape, np.nan)
        infos = []
        t0 = time.time()
        for k, case, inner in fold_cases(name):
            Pk, info = predict_fold(case, inner)
            P[case.valid] = Pk[case.valid]
            infos.append(info)
        np.savez(path, P=P, seconds=time.time() - t0)
        (RO_DIR / f"{name}__{label}.json").write_text(json.dumps(infos, indent=1, default=str))
    return scores(full, P, rows), P


# ----- machine-learning learners with nested hyperparameter search -------------------------------
def ml_fold(model_name, n_trials=None):
    from bench_ml import N_TRIALS, fit_predict, space

    def predict_fold(case, inner):
        f = ml_features(case)
        inner_va = case.train & (case.frame.index >= inner)
        inner_tr = case.train & ~inner_va
        P = np.full(case.Y.shape, np.nan)
        best = {}
        for s in range(3):
            y = case.Y[:, s]
            vm = inner_va & ~np.isnan(y)

            def objective(t):
                p = space(model_name, t)
                pred = fit_predict(model_name, p, f, y, inner_tr)
                return float(np.sqrt(np.mean((y[vm] - pred[vm]) ** 2)))

            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=s))
            study.optimize(objective, n_trials=n_trials or N_TRIALS[model_name])
            best[s] = study.best_params
            P[:, s] = fit_predict(model_name, space(model_name, optuna.trial.FixedTrial(study.best_params)),
                                  f, y, case.train)
        return P, best

    return predict_fold
