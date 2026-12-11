"""Rolling-origin evaluation of cascade variants.

Usage: python ro_casc.py ismailia,uci variant1,variant2
"""
import sys
import time

import numpy as np

from common import fmt
from cpt.model import Config, grid_then_profile
from protocol import run

GRID = {
    "ismailia": dict(hrt_grid=([0.5, 2], [1, 4], [1, 4]), theta_grid=(1.02, 1.06)),
    "uci": dict(hrt_grid=([0.05, 0.3], [0.1, 0.5], [1, 5, 27]), theta_grid=(1.0,)),
}
CAP = {"ismailia": (5.0, 160.0, 20.0), "uci": (5.0, 50.0, 20.0)}


def spec(name, label):
    """Configuration keyword arguments and options for a named variant."""
    parts = label.split("+")
    kw, use_x = {}, False
    for p in parts:
        if p == "sat":
            kw["capacity"] = CAP[name]
        elif p.startswith("src"):
            kw["background"] = tuple(str(s + 1) in p[3:] for s in range(3))
        elif p == "x":
            use_x = True
    return kw, use_x


HP_GRID = {"theta": (1.02, 1.04, 1.06, 1.08), "R2": (np.inf, 50.0, 160.0, 500.0), "R3": (np.inf, 5.0, 20.0, 80.0)}


THETA_LIT = 1.05  # design Arrhenius coefficient of BOD removal in stabilization ponds


def select_hyper(case, inner, kw, X, cycles=2, crit="valid", lit=False):
    """Coordinate search of (theta, R2, R3), scored on the inner block (valid) or by training MSE (train).

    The training criterion treats theta and the capacities as physical parameters estimated with the
    rest of the model; it returns the fitted model as well.
    """
    from cpt.bispectral import BiConfig, BiSpectralCascade
    inner_va = case.train & (case.frame.index >= inner)
    inner_tr = case.train & ~inner_va
    models = {}
    sat = "capacity" in kw
    hp = {"theta": (THETA_LIT if lit else 1.06) if case.has_temp else 1.0, "R2": np.inf, "R3": np.inf}
    keys = (["theta"] if case.has_temp and not lit else []) + (["R2", "R3"] if sat else [])
    cache = {}

    def score(h):
        key = tuple(h[k] for k in ("theta", "R2", "R3"))
        if key not in cache:
            cfg = {**kw, "theta": h["theta"], "capacity": (np.inf, h["R2"], h["R3"]) if sat else None}
            if crit == "train":
                m = BiSpectralCascade(BiConfig(**cfg), case.q_ref).fit(case.c0, case.q, case.temp, case.Y, case.train,
                                                                       X=X)
                models[key], cache[key] = m, m.mse
            else:
                m = BiSpectralCascade(BiConfig(**cfg), case.q_ref).fit(case.c0, case.q, case.temp, case.Y, inner_tr,
                                                                       X=X)
                P = m.predict_log(case.c0, case.q, case.temp, X=X)
                cache[key] = float(np.mean([np.sqrt(np.nanmean((case.Y[inner_va, s] - P[inner_va, s]) ** 2))
                                            for s in range(3)]))
        return cache[key]

    for _ in range(cycles):
        for k in keys:
            hp[k] = min(HP_GRID[k], key=lambda v: score({**hp, k: v}))
    out = {"theta": hp["theta"], "capacity": (np.inf, hp["R2"], hp["R3"]) if sat else None}
    if crit == "train":
        score(hp)
        return out, models[tuple(hp[k] for k in ("theta", "R2", "R3"))]
    return out


def select_struct(case, parts, X):
    """Ablations: one reactivity class (k1) and/or one compartment per stage (t1), fitted by training MSE."""
    from cpt.bispectral import TAU_GRID, BiConfig, BiSpectralCascade
    from cpt.model import K_GRID
    th = (THETA_LIT if "lit" in parts else 1.06) if case.has_temp else 1.0
    st = {"k": K_GRID[8], "tau": [1.0, 3.0, 10.0]}
    cache = {}

    def mse(s):
        key = (s["k"], tuple(s["tau"]))
        if key not in cache:
            cfg = {"theta": th}
            if "k1" in parts:
                cfg["k_grid"] = np.array([s["k"]])
            if "t1" in parts:
                cfg["tau_grid"] = np.array(s["tau"])[:, None]
            cache[key] = BiSpectralCascade(BiConfig(**cfg), case.q_ref).fit(case.c0, case.q, case.temp, case.Y,
                                                                            case.train, X=X).mse
        return cache[key]

    for _ in range(2):
        if "k1" in parts:
            st["k"] = min(K_GRID, key=lambda v: mse({**st, "k": v}))
        if "t1" in parts:
            for s in range(3):
                st["tau"][s] = min(TAU_GRID, key=lambda v: mse({**st, "tau": st["tau"][:s] + [v] + st["tau"][s + 1:]}))
    out = {}
    if "k1" in parts:
        out["k_grid"] = np.array([st["k"]])
    if "t1" in parts:
        out["tau_grid"] = np.array(st["tau"])[:, None]
    return out


def bispectral_fold(name, label):
    from cpt.bispectral import BiConfig, BiSpectralCascade
    kw0, use_x = spec(name, label)
    parts = label.split("+")
    hpo = "hpo" in parts
    mle = "mle" in parts
    bg = kw0.pop("background", None)
    if bg is not None:
        kw0["sources"] = bg
    if "capacity" in kw0:
        kw0["capacity"] = (np.inf,) + tuple(kw0["capacity"][1:])

    def predict_fold(case, inner):
        X = case.innov if use_x else None
        kw = {**kw0, **(select_struct(case, parts, X) if ("k1" in parts or "t1" in parts) else {})}
        if mle:
            hp, m = select_hyper(case, inner, kw, X, crit="train", lit="lit" in parts)
            info = {"hp": hp, "k_grid": m.cfg.k_grid.tolist(), "tau_grid": np.asarray(m.cfg.tau_grid).tolist(),
                    "w": m.w.tolist(), "a": [a.tolist() for a in m.a],
                    "G": None if m.G is None else m.G.tolist(), "mse": m.mse}
            return m.predict_log(case.c0, case.q, case.temp, X=X), info
        if hpo:
            hp = select_hyper(case, inner, kw, X)
            m = BiSpectralCascade(BiConfig(**{**kw, **hp}), case.q_ref).fit(case.c0, case.q, case.temp, case.Y,
                                                                          case.train, X=X)
            info = {"hp": hp, "k_grid": m.cfg.k_grid.tolist(), "tau_grid": np.asarray(m.cfg.tau_grid).tolist(),
                    "w": m.w.tolist(), "a": [a.tolist() for a in m.a],
                    "G": None if m.G is None else m.G.tolist(), "mse": m.mse}
            return m.predict_log(case.c0, case.q, case.temp, X=X), info
        best = None
        for th in (GRID[name]["theta_grid"] if case.has_temp else (1.0,)):
            m = BiSpectralCascade(BiConfig(theta=th, **kw), case.q_ref).fit(case.c0, case.q, case.temp, case.Y,
                                                                            case.train, X=X)
            if best is None or m.mse < best.mse:
                best = m
        P = best.predict_log(case.c0, case.q, case.temp, X=X)
        info = {"theta": best.cfg.theta, "w": best.w.tolist(), "a": [a.tolist() for a in best.a],
                "G": None if best.G is None else best.G.tolist(), "mse": best.mse}
        return P, info

    return predict_fold


def cascade_fold(name, label):
    if label.startswith("bi"):
        return bispectral_fold(name, label)
    kw, use_x = spec(name, label)

    def predict_fold(case, inner):
        X = case.innov if use_x else None
        extra = dict(kb_grid=(0.03, 0.3)) if "background" in kw else {}
        m = grid_then_profile(Config(hrt=(1, 1, 1), k_b=0.1, **kw), case.q_ref, case.c0, case.q, case.temp, case.Y,
                              case.train, fix_theta=not case.has_temp, X=X, **GRID[name], **extra)
        P = m.predict_log(case.c0, case.q, case.temp, X=X)
        c = m.cfg
        info = {"hrt": c.hrt, "theta": c.theta, "capacity": c.capacity, "k_b": c.k_b, "w": m.w.tolist(),
                "G": None if m.G is None else m.G.tolist(), "mse": m.mse}
        return P, info

    return predict_fold


if __name__ == "__main__":
    cases = sys.argv[1].split(",")
    labels = sys.argv[2].split(",")
    for cname in cases:
        for label in labels:
            t0 = time.time()
            sc, _ = run(cname, "casc_" + label, cascade_fold(cname, label))
            print(cname, f"{label:14s}", fmt(sc), f"[{time.time() - t0:.0f}s]", flush=True)
