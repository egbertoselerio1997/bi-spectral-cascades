"""Saturating spectral cascade.

Influent BOD is a non-negative mixture of first-order reactivity classes with weights w_j on a fixed
rate grid k_j. Every class moves through a cascade of completely mixed stages with time-varying flow
Q(t) and temperature T(t). Within stage s all classes share one saturation clock phi_s(t),

    dc_{s,j}/dt = (Q/V_s)(c_{s-1,j} - c_{s,j}) - phi_s k_j theta^(T-20) c_{s,j},
    phi_s = 1 / (1 + D_s / R_s),     D_s = theta^(T-20) sum_j k_j c_{s,j},

where D_s is the first-order oxygen demand of the stage contents and R_s its removal capacity. The
total removal rate D_s phi_s = D_s R_s / (R_s + D_s) never exceeds R_s. Given the clocks the stage
outputs are linear in w, so the spectrum is estimated by non-negative least squares and the clocks
by a monotone fixed point. An optional background source adds material of rate k_b at chosen stages,
which then passes through the downstream stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import lsq_linear, minimize, nnls

from .dynamics import _cstr_stage

K_GRID = np.r_[0.0, np.logspace(-2, 1.5, 15)]


@dataclass(frozen=True)
class Config:
    hrt: tuple                      # stage residence times at the reference flow (d)
    theta: float = 1.0              # Arrhenius temperature coefficient
    capacity: tuple | None = None   # removal capacity R_s (mg/L/d); inf disables saturation
    background: tuple | None = None # True where a stage generates background material
    k_b: float = 0.0                # first-order rate of background material in later stages (1/d)
    gamma: float | None = None      # dilution exponent, c_in = C0 (Q/Q_ref)^(-gamma); None fixes 0
    bg_mode: str = "source"         # "source" (volumetric production) or "floor" (additive level)
    k_grid: np.ndarray = field(default_factory=lambda: K_GRID.copy(), compare=False)

    @property
    def n_stages(self) -> int:
        return len(self.hrt)


def _nnls(A, b):
    try:
        return nnls(A, b, maxiter=50 * A.shape[1])[0]
    except RuntimeError:
        return lsq_linear(A, b, bounds=(0, np.inf), method="bvls").x


class SaturatingCascade:
    """Simulator and estimator for the saturating spectral cascade."""

    def __init__(self, cfg: Config, q_ref: float):
        self.cfg = cfg
        self.q_ref = float(q_ref)
        self.w = None

    # ----- simulation -------------------------------------------------------------------------
    def _blocks(self, c0, q, temp, clocks):
        cfg = self.cfg
        kt = cfg.theta ** (np.asarray(temp, float) - 20.0)
        r_all = [np.asarray(q, float) / (h * self.q_ref) for h in cfg.hrt]
        c_in = np.asarray(c0, float)
        if cfg.gamma:
            c_in = c_in * (np.asarray(q, float) / self.q_ref) ** (-cfg.gamma)
        u = np.repeat(c_in[:, None], cfg.k_grid.size, axis=1)
        bg = [s for s in range(cfg.n_stages) if cfg.background is not None and cfg.background[s]]
        ub = np.zeros((len(u), len(bg)))
        kb = np.full(len(bg), cfg.k_b)
        bg_mode = cfg.bg_mode
        out = []
        for s in range(cfg.n_stages):
            kts = kt if clocks[s] is None else kt * clocks[s]
            u = _cstr_stage(u, r_all[s], kts, cfg.k_grid.astype(float))
            if len(bg):
                if bg_mode == "source":
                    # A volumetric source in a mixed stage acts as an inflow concentration proportional
                    # to V/Q. Scaling by the reference residence time makes the weight the produced
                    # concentration (mg/L) at the reference flow.
                    for i, r in enumerate(bg):
                        if r == s:
                            ub[:, i] = self.q_ref / np.asarray(q, float)
                    ub = _cstr_stage(ub, r_all[s], kts, kb)
                else:
                    ub = _cstr_stage(ub, r_all[s], kts, kb) if s > 0 else ub
                    for i, r in enumerate(bg):
                        if r == s:
                            ub[:, i] = 1.0
            out.append(np.hstack([u, ub]) if len(bg) else u)
        return out, kt

    def _rates(self):
        cfg = self.cfg
        n_bg = 0 if cfg.background is None else int(np.sum(cfg.background))
        return np.r_[cfg.k_grid, np.full(n_bg, cfg.k_b)]

    def _clocks(self, blocks, kt, w, clocks):
        cfg = self.cfg
        if cfg.capacity is None:
            return clocks
        rates = self._rates()
        new = []
        for s in range(cfg.n_stages):
            R = cfg.capacity[s]
            if not np.isfinite(R):
                new.append(None)
                continue
            demand = kt * (blocks[s] @ (w * rates))
            phi = 1.0 / (1.0 + demand / R)
            new.append(phi if clocks[s] is None else 0.5 * clocks[s] + 0.5 * phi)
        return new

    def simulate(self, c0, q, temp, w=None, n_iter=12):
        """Return the stage concentrations (n, S) and the converged clocks for weights w."""
        w = self.w if w is None else w
        clocks = [None] * self.cfg.n_stages
        blocks, kt = self._blocks(c0, q, temp, clocks)
        if self.cfg.capacity is not None and np.any(np.isfinite(self.cfg.capacity)):
            for _ in range(n_iter):
                clocks = self._clocks(blocks, kt, w, clocks)
                blocks, kt = self._blocks(c0, q, temp, clocks)
        C = np.column_stack([b @ w for b in blocks])
        return C, clocks

    # ----- estimation -------------------------------------------------------------------------
    @staticmethod
    def _log_nnls(blocks, Y, rows, w=None, iters=25, offset=None):
        rs = [rows & ~np.isnan(Y[:, s]) for s in range(Y.shape[1])]
        A = np.vstack([b[r] for b, r in zip(blocks, rs)])
        off = 0.0 if offset is None else np.concatenate([offset[r, s] for s, r in enumerate(rs)])
        yy = np.concatenate([Y[r, s] for s, r in enumerate(rs)]) - off
        if w is None:
            w = _nnls(A / np.exp(yy)[:, None], np.ones_like(yy))
        for _ in range(iters):
            yh = np.maximum(A @ w, 1e-9)
            w = 0.5 * w + 0.5 * _nnls(A / yh[:, None], yy - np.log(yh) + 1.0)
        res = yy - np.log(np.maximum(A @ w, 1e-9))
        return w, float(np.mean(res ** 2))

    def _obs_coef(self, blocks, w, Y, rows, X):
        """Per-stage least-squares loadings of the log residual on the observation covariates X."""
        G = np.zeros((Y.shape[1], X.shape[1]))
        for s, b in enumerate(blocks):
            r = rows & ~np.isnan(Y[:, s])
            res = Y[r, s] - np.log(np.maximum(b[r] @ w, 1e-9))
            G[s] = np.linalg.lstsq(X[r], res, rcond=None)[0]
        return G

    def fit(self, c0, q, temp, Y, rows, outer=8, X=None):
        """Fit the spectrum to log stage concentrations Y (n, S) on the boolean rows.

        X is an optional (n, p) matrix of observation covariates whose per-stage loadings enter the
        log predictor additively, such as the same-day influent innovation that carries the shared
        laboratory batch error.
        """
        clocks = [None] * self.cfg.n_stages
        blocks, kt = self._blocks(c0, q, temp, clocks)
        G = None if X is None else np.zeros((Y.shape[1], X.shape[1]))
        off = None
        w, mse = self._log_nnls(blocks, Y, rows)
        sat = self.cfg.capacity is not None and np.any(np.isfinite(self.cfg.capacity))
        n_outer = outer if (sat or X is not None) else 0
        for _ in range(n_outer):
            if sat:
                for _ in range(2):
                    clocks = self._clocks(blocks, kt, w, clocks)
                    blocks, kt = self._blocks(c0, q, temp, clocks)
            if X is not None:
                G = self._obs_coef(blocks, w, Y, rows, X)
                off = X @ G.T
            w, mse = self._log_nnls(blocks, Y, rows, w, offset=off)
        self.w, self.mse, self.clocks, self.G = w, mse, clocks, G
        return self

    def predict_log(self, c0, q, temp, X=None):
        C, _ = self.simulate(c0, q, temp)
        P = np.log(np.maximum(C, 1e-9))
        if X is not None and self.G is not None:
            P = P + X @ self.G.T
        return P

    # ----- interpretation ---------------------------------------------------------------------
    def spectrum(self):
        n = self.cfg.k_grid.size
        return dict(zip(np.round(self.cfg.k_grid, 4), self.w[:n])), self.w[n:]


BOUNDS = {"hrt": (0.05, 60.0), "theta": (1.0, 1.12), "capacity": (0.5, 2000.0), "k_b": (1e-3, 10.0)}
HRT_LOWER = None  # optional per-stage lower bounds on the residence times (d)


def _vec(cfg: Config):
    cap = [] if cfg.capacity is None else [np.log(c) for c in cfg.capacity if np.isfinite(c)]
    kb = [np.log(cfg.k_b)] if cfg.background is not None and any(cfg.background) else []
    g = [] if cfg.gamma is None else [cfg.gamma]
    return np.r_[np.log(cfg.hrt), np.log(cfg.theta), cap, kb, g]


def _clip_exp(x, name, lo=None):
    lo0, hi = BOUNDS[name]
    lo = lo0 if lo is None else max(lo, lo0)
    return float(np.exp(np.clip(x, np.log(lo), np.log(hi))))


def _unvec(cfg: Config, v):
    S = cfg.n_stages
    hrt = tuple(_clip_exp(x, "hrt", None if HRT_LOWER is None else HRT_LOWER[s]) for s, x in enumerate(v[:S]))
    theta = _clip_exp(v[S], "theta")
    i = S + 1
    cap = cfg.capacity
    if cap is not None:
        cap = list(cap)
        for s in range(S):
            if np.isfinite(cap[s]):
                cap[s] = _clip_exp(v[i], "capacity")
                i += 1
        cap = tuple(cap)
    kb = cfg.k_b
    if cfg.background is not None and any(cfg.background):
        kb = _clip_exp(v[i], "k_b")
        i += 1
    g = cfg.gamma
    if g is not None:
        g = float(np.clip(v[i], -1.0, 2.0))
    return replace(cfg, hrt=hrt, theta=theta, capacity=cap, k_b=kb, gamma=g)


def grid_then_profile(cfg: Config, q_ref, c0, q, temp, Y, rows, hrt_grid, theta_grid=(1.0,), kb_grid=None,
                      fix_theta=False, maxiter=200, X=None):
    """Seed the profile likelihood with the best point of a coarse grid, then refine it."""
    import itertools
    best = None
    kbs = kb_grid if (kb_grid is not None and cfg.background is not None and any(cfg.background)) else [cfg.k_b]
    for th, kb, *h in itertools.product(theta_grid, kbs, *hrt_grid):
        c = replace(cfg, hrt=tuple(h), theta=th, k_b=kb)
        m = SaturatingCascade(c, q_ref).fit(c0, q, temp, Y, rows, outer=4, X=X)
        if best is None or m.mse < best.mse:
            best = m
    return profile_fit(best.cfg, q_ref, c0, q, temp, Y, rows, fix_theta=fix_theta, maxiter=maxiter, X=X)


def profile_fit(cfg: Config, q_ref, c0, q, temp, Y, rows, fix_theta=False, maxiter=150, X=None):
    """Refine the physical parameters by Nelder-Mead on the profiled (NNLS) log-space loss."""
    def loss(v):
        c = _unvec(cfg, v)
        if fix_theta:
            c = replace(c, theta=cfg.theta)
        try:
            return SaturatingCascade(c, q_ref).fit(c0, q, temp, Y, rows, X=X).mse
        except (FloatingPointError, ValueError):
            return 1e6
    v0 = _vec(cfg)
    res = minimize(loss, v0, method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-6, "initial_simplex": None})
    best = _unvec(cfg, res.x)
    if fix_theta:
        best = replace(best, theta=cfg.theta)
    return SaturatingCascade(best, q_ref).fit(c0, q, temp, Y, rows, X=X)
