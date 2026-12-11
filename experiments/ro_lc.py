"""Data-efficiency curves on the rolling folds.

Every fold keeps the full input history (influent, flow, temperature) but only the last N days of
stage measurements before the origin as labelled training rows. Learners with hyperparameters search
them on the last third of that window. Usage: python ro_lc.py uci 60,120 casc,pkc_free,rf,gru
"""
from __future__ import annotations

import copy
import sys
import time

import numpy as np
import pandas as pd

from common import fmt
from protocol import ml_fold, run


def truncated(predict_fold, n_days):
    def wrapped(case, inner):
        origin = case.frame.index[case.valid].min()
        start = origin - pd.Timedelta(days=n_days)
        c = copy.copy(case)
        c.train = case.train & (case.frame.index >= start)
        return predict_fold(c, origin - pd.Timedelta(days=max(n_days // 3, 14)))

    return wrapped


def learner(cname, label):
    if label == "casc":
        from ro_casc import cascade_fold
        return cascade_fold(cname, FINAL)
    if label.startswith("pkc") or label.startswith("kcstar"):
        from ro_mech import mech_fold
        return mech_fold(label)
    if label == "gru":
        from ro_seq import N_TRIALS, gru_fold
        return gru_fold(N_TRIALS)
    return ml_fold(label)


FINAL = "bi+sat+mle+lit+x"

if __name__ == "__main__":
    cname = sys.argv[1]
    for n in map(int, sys.argv[2].split(",")):
        for label in sys.argv[3].split(","):
            t0 = time.time()
            sc, _ = run(cname, f"lc{n}_{label}", truncated(learner(cname, label), n))
            print(cname, n, f"{label:9s}", fmt(sc), f"[{time.time() - t0:.0f}s]", flush=True)
