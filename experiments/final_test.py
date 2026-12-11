"""Sealed test. Every model refits on all development rows and scores the reserved test years once.

The cascade estimates its saturation capacities by training likelihood with the design Arrhenius
coefficient. Machine-learning, sequence and mechanistic baselines search their hyperparameters on the
last development block (the same inner split as the last rolling fold) and refit on all development
rows. Usage: python final_test.py uci,ismailia casc_bi+sat+mle+lit+x,ridge,gru,mech_pkc_free
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from common import RESULTS, fmt, load_case, scores

TEST_DIR = RESULTS / "test"
TEST_DIR.mkdir(exist_ok=True)
INNER = {"ismailia": "2005-01-01", "uci": "1991-03-01"}


def test_case(name):
    case = load_case(name, final=True)
    case.valid = case.test.copy()
    return case


def learner(cname, label):
    if label.startswith("casc_"):
        from ro_casc import cascade_fold
        return cascade_fold(cname, label[5:])
    if label.startswith("mech_"):
        from ro_mech import mech_fold
        return mech_fold(label[5:])
    if label == "gru":
        from ro_seq import N_TRIALS, gru_fold
        return gru_fold(N_TRIALS)
    from protocol import ml_fold
    return ml_fold(label)


def run_test(name, label):
    path = TEST_DIR / f"{name}__{label}.npz"
    case = test_case(name)
    if path.exists():
        P = np.load(path)["P"]
    else:
        t0 = time.time()
        P, info = learner(name, label)(case, pd.Timestamp(INNER[name]))
        P = np.where(case.test[:, None], P, np.nan)
        np.savez(path, P=P, seconds=time.time() - t0)
        (TEST_DIR / f"{name}__{label}.json").write_text(json.dumps(info, indent=1, default=str))
    return scores(case, P, case.test), P


if __name__ == "__main__":
    for cname in sys.argv[1].split(","):
        for label in sys.argv[2].split(","):
            t0 = time.time()
            sc, _ = run_test(cname, label)
            print(cname, f"{label:24s}", fmt(sc), f"[{time.time() - t0:.0f}s]", flush=True)
