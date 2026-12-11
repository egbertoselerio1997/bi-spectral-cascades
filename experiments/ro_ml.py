"""Rolling-origin benchmark of the machine-learning learners with nested hyperparameter search.

Usage: python ro_ml.py uci,ismailia ridge,svr,rf,lgbm,xgb,mlp,gp
"""
import sys
import time

from common import fmt
from protocol import ml_fold, run

cases = sys.argv[1].split(",")
names = sys.argv[2].split(",")
for cname in cases:
    for name in names:
        t0 = time.time()
        sc, _ = run(cname, name, ml_fold(name))
        print(cname, f"{name:6s}", fmt(sc), f"[{time.time() - t0:.0f}s]", flush=True)
