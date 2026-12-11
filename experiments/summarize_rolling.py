"""Tabulate every cached rolling-origin run. Pooled and per-fold log-RMSE, and per-fold bias.

Usage: python summarize_rolling.py [case] [--folds]
"""
import sys

import numpy as np

from protocol import FOLDS, RO_DIR, pooled
from common import scores

cases = [a for a in sys.argv[1:] if not a.startswith("--")] or ["uci", "ismailia"]
show_folds = "--folds" in sys.argv
for name in cases:
    full, rows = pooled(name)
    res = []
    for p in sorted(RO_DIR.glob(f"{name}__*.npz")):
        P = np.load(p)["P"]
        sc = scores(full, P, rows)
        d = [sc[f"day{s}"] for s in (1, 2, 3)]
        w = [sc[f"wk{s}"] for s in (1, 2, 3)]
        res.append((np.mean(d), p.stem.split("__")[1], d, w, P))
    print(f"== {name} (pooled over {len(FOLDS[name])} folds)")
    for m, label, d, w, P in sorted(res):
        line = f"{label:18s} day {d[0]:.3f} {d[1]:.3f} {d[2]:.3f} mean {m:.3f} | wk {w[0]:.3f} {w[1]:.3f} {w[2]:.3f} mean {np.mean(w):.3f}"
        print(line)
        if show_folds:
            for fit_end, eval_end, _ in FOLDS[name]:
                r = (full.frame.index >= fit_end) & (full.frame.index < eval_end)
                e = [full.Y[r, s] - P[r, s] for s in range(3)]
                rm = [np.sqrt(np.nanmean(x ** 2)) for x in e]
                bi = [np.nanmean(x) for x in e]
                print(f"    {fit_end[:7]} rmse {rm[0]:.3f} {rm[1]:.3f} {rm[2]:.3f} bias {bi[0]:+.3f} {bi[1]:+.3f} {bi[2]:+.3f}")
