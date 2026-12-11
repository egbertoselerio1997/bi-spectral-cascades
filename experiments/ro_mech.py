"""Rolling-origin evaluation of the mechanistic baselines.

Usage: python ro_mech.py uci,ismailia kcstar,pkc,pkc_free
The suffix _free lifts the physical bounds (P_s >= 1, C*_s <= median stage concentration).
"""
import sys
import time

from common import fmt
from cpt.mechanistic import MechanisticCascade
from protocol import run


def mech_fold(label):
    kind, physical = label.split("_")[0], not label.endswith("_free")

    def predict_fold(case, inner):
        m = MechanisticCascade(kind, case.q_ref, fit_theta=case.has_temp, physical=physical).fit(
            case.c0, case.q, case.temp, case.Y, case.train, X=case.innov)
        return m.predict_log(case.c0, case.q, case.temp, X=case.innov), {**m.params(), "mse": m.mse}

    return predict_fold


if __name__ == "__main__":
    for cname in sys.argv[1].split(","):
        for label in sys.argv[2].split(","):
            t0 = time.time()
            sc, _ = run(cname, "mech_" + label, mech_fold(label))
            print(cname, f"{label:10s}", fmt(sc), f"[{time.time() - t0:.0f}s]", flush=True)
