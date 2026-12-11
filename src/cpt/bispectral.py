"""Bi-spectral cascade with stage sources.

The influent is a non-negative mixture of first-order reactivity classes (rates k_j, weights w_j),
and every stage is a non-negative mixture of parallel completely mixed compartments with reference
residence times tau_m and flow-fraction weights a_{s,m}. Both mixtures are completely monotone, so the
steady pass-through of stage s for class j is a Stieltjes function of the rate,

    g_s(k) = sum_m a_{s,m} / (1 + k tau_m Q_ref / Q),

and the stage-s effluent of the influent is sum_j w_j prod_{r<=s} g_r(k_j) c_0. A stage may also
release material (benthic feedback, algal biomass) at a mass rate L_b that mixes into its inflow as the
concentration L_b / Q. The released material has its own non-negative reactivity spectrum beta_{b,j}
and passes through stage b and every later stage. A released class of rate k contributes
L tau / (1 + k tau) inside a mixed stage, so the spectrum interpolates between a flow-diluted release
(small k) and a flow-independent floor (large k). The dynamic model replaces each steady factor by the
exact daily response of a mixed compartment with time-varying flow and temperature. The effluent is
multilinear in (w, beta, a_1, ..., a_S), so each block is a non-negative least-squares problem given
the others, and block-coordinate descent in log space estimates all of them without any search over
residence times.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dynamics import _cstr_stage
from .model import K_GRID, _nnls

TAU_GRID = np.array([0.02, 0.2, 1.0, 3.0, 10.0, 30.0])


@dataclass
class BiConfig:
    n_stages: int = 3
    theta: float | tuple = 1.0      # Arrhenius coefficient, shared or one per stage
    theta_grid: tuple | None = None  # joint (k, theta) classes: every rate class at every theta value
    capacity: tuple | None = None   # removal capacity per stage (mg/L/d); inf disables saturation
    sources: tuple | None = None    # True where a stage releases material
    source_theta: float = 1.0       # Arrhenius coefficient of the release rate (benthic feedback)
    conserve: bool = False          # mixtures of stages after the first sum to one
    k_grid: np.ndarray = field(default_factory=lambda: K_GRID.copy())
    tau_grid: np.ndarray = field(default_factory=lambda: TAU_GRID.copy())  # shared (M,) or per stage (S, M)


class BiSpectralCascade:
    def __init__(self, cfg: BiConfig, q_ref: float):
        self.cfg, self.q_ref = cfg, float(q_ref)
        M, S = np.shape(cfg.tau_grid)[-1], cfg.n_stages
        self.a = [np.full(M, 1.0 / M) for _ in range(S)]
        G = 1 if cfg.theta_grid is None else len(cfg.theta_grid)
        self.k_cls = np.tile(np.asarray(cfg.k_grid, float), G)
        self.g_cls = np.repeat(np.arange(G), np.size(cfg.k_grid))
        self.n_ch = 0
        self.coef = None
        self.G = None
        self.clocks = [None] * S

    def _setup(self, U):
        """Injection points: the influent BOD, extra influent channels, then stage sources."""
        S = self.cfg.n_stages
        self.n_ch = 0 if U is None else U.shape[1]
        src = [s for s in range(S) if self.cfg.sources is not None and self.cfg.sources[s]]
        self.starts = [0] * (1 + self.n_ch) + src
        self.kinds = ["c0"] + [("u", i) for i in range(self.n_ch)] + ["src"] * len(src)

    @property
    def w(self):
        return self.coef[0]

    @property
    def channels(self):
        return self.coef[1:1 + self.n_ch]

    @property
    def beta(self):
        return {b: c for b, c in zip(self.starts[1 + self.n_ch:], self.coef[1 + self.n_ch:])}

    # ----- path tensors -------------------------------------------------------------------------
    def _paths(self, c0, q, temp, clocks, U=None):
        """T[i][s] has shape (M,)*(s-start_i+1) + (n, J): class responses along every compartment path."""
        cfg = self.cfg
        q = np.asarray(q, float)
        S = cfg.n_stages
        tg = np.broadcast_to(np.atleast_2d(np.asarray(cfg.tau_grid, float)), (S, np.shape(cfg.tau_grid)[-1]))
        M = tg.shape[1]
        kt = self._kt(temp)
        rates = [[q / (tau * self.q_ref) for tau in tg[s]] for s in range(S)]
        kts = [kt[s] if clocks[s] is None else kt[s] * clocks[s][None, :] for s in range(S)]
        T = []
        for i, b in enumerate(self.starts):
            kind = self.kinds[i]
            rel = self.q_ref / q * cfg.source_theta ** (np.asarray(temp, float) - 20.0)
            src = (np.asarray(c0, float) if kind == "c0" else rel if kind == "src"
                   else np.asarray(U[:, kind[1]], float))
            u0 = np.repeat(src[:, None], self.k_cls.size, axis=1)
            Ti, prev = {}, {(): u0}
            for s in range(b, S):
                cur = {p + (m,): self._sim(u, rates[s][m], kts[s]) for p, u in prev.items() for m in range(M)}
                arr = np.empty((M,) * (s - b + 1) + u0.shape)
                for p, v in cur.items():
                    arr[p] = v
                Ti[s] = arr
                prev = cur
            T.append(Ti)
        return T, kt

    def _sim(self, u, r, ktg):
        """One mixed compartment for every class; ktg holds the temperature factor of each theta group."""
        if ktg.shape[0] == 1:
            return _cstr_stage(u, r, ktg[0], self.k_cls)
        out = np.empty_like(u)
        for g in range(ktg.shape[0]):
            cols = self.g_cls == g
            out[:, cols] = _cstr_stage(np.ascontiguousarray(u[:, cols]), r, ktg[g], self.k_cls[cols])
        return out

    def _kt(self, temp):
        """Per stage, an array (G, n) of Arrhenius factors, one row per theta group."""
        dT = np.asarray(temp, float) - 20.0
        if self.cfg.theta_grid is not None:
            ktg = np.array([th ** dT for th in self.cfg.theta_grid])
            return [ktg] * self.cfg.n_stages
        th = np.broadcast_to(np.asarray(self.cfg.theta, float), (self.cfg.n_stages,))
        return [(t ** dT)[None, :] for t in th]

    @staticmethod
    def _contract_all(T_s, a_list):
        out = T_s
        for a in a_list:
            out = np.tensordot(a, out, axes=([0], [0]))
        return out  # (n, J)

    @staticmethod
    def _contract_free(T_s, a_list, free):
        """Contract every compartment axis except `free`; result has shape (M, n, J)."""
        out = np.moveaxis(T_s, free, 0)
        for r, a in enumerate(a_list):
            if r != free:
                out = np.tensordot(a, out, axes=([0], [1]))
        return out

    def _alist(self, i, s):
        return self.a[self.starts[i]: s + 1]

    def _stage(self, T, s, weights=None):
        """Stage-s concentration summed over injections; weights rescales every class (e.g. by k)."""
        out = 0.0
        for i, b in enumerate(self.starts):
            if b <= s:
                c = self.coef[i] if weights is None else self.coef[i] * weights
                out = out + self._contract_all(T[i][s], self._alist(i, s)) @ c
        return out

    # ----- estimation ---------------------------------------------------------------------------
    @staticmethod
    def _irls(blocks, Y, rows, beta, off, iters=15, eq=False):
        """Log-space IRLS for one non-negative block of the model C_s = D_s beta + c_s."""
        A, yy, cc = [], [], []
        for s, blk in enumerate(blocks):
            if blk is None:
                continue
            D, c = blk
            r = rows & ~np.isnan(Y[:, s])
            A.append(D[r])
            cc.append((np.zeros(len(D)) + c)[r])
            yy.append(Y[r, s] - (0.0 if off is None else off[r, s]))
        A, yy, cc = np.vstack(A), np.concatenate(yy), np.concatenate(cc)
        lam = 10.0 * np.sqrt(len(yy))
        if beta is None:
            beta = _nnls(A / np.exp(yy)[:, None], np.ones_like(yy))

        def obj(b):
            r = yy - np.log(np.maximum(A @ b + cc, 1e-9))
            return r @ r + (lam * (b.sum() - 1.0)) ** 2 if eq else r @ r

        fb = obj(beta)
        for _ in range(iters):
            h = np.maximum(A @ beta + cc, 1e-9)
            Aw, tgt = A / h[:, None], yy - np.log(h) + 1.0 - cc / h
            if eq:
                Aw, tgt = np.vstack([Aw, np.full((1, A.shape[1]), lam)]), np.r_[tgt, lam]
            cand, step = _nnls(Aw, tgt), 1.0
            while step > 1e-3:  # backtracking keeps every block step a descent step
                nb = beta + step * (cand - beta)
                fn = obj(nb)
                if fn <= fb:
                    break
                step *= 0.5
            else:
                break
            converged = fb - fn < 1e-10 * max(fb, 1.0)
            beta, fb = nb, fn
            if converged:
                break
        return beta

    def _loss(self, T, Y, rows, off):
        C = np.column_stack([self._stage(T, s) for s in range(self.cfg.n_stages)])
        P = np.log(np.maximum(C, 1e-9)) + (0.0 if off is None else off)
        R = (Y - P)[rows]
        return float(np.nanmean(R ** 2)), C

    def _clock_update(self, T, kt, clocks):
        cfg = self.cfg
        if cfg.capacity is None:
            return clocks
        new = []
        for s in range(cfg.n_stages):
            R = cfg.capacity[s]
            if not np.isfinite(R):
                new.append(None)
                continue
            phi = 1.0 / (1.0 + self._removal(T, kt, s) / R)
            new.append(phi if clocks[s] is None else 0.5 * clocks[s] + 0.5 * phi)
        return new

    def _removal(self, T, kt, s):
        """Unsaturated first-order removal rate in stage s, sum_j k_j theta_j^(T-20) c_{s,j} (mg/L/d)."""
        kfac = kt[s][self.g_cls].T * self.k_cls[None, :]
        out = 0.0
        for i, b in enumerate(self.starts):
            if b <= s:
                out = out + np.sum(self._contract_all(T[i][s], self._alist(i, s)) * kfac * self.coef[i][None, :], 1)
        return out

    def fit(self, c0, q, temp, Y, rows, X=None, U=None, sweeps=12, outer=3, init=None):
        self._setup(U)
        if init is not None:
            self._warm(init)
        S, J = self.cfg.n_stages, self.k_cls.size
        n = len(np.asarray(c0))
        clocks = [None] * S if init is None else list(init.clocks)
        sat = self.cfg.capacity is not None and np.any(np.isfinite(self.cfg.capacity))
        off = None if (init is None or init.G is None or X is None) else X @ init.G.T
        self.trace = []
        for _ in range(outer if sat else 1):
            T, kt = self._paths(c0, q, temp, clocks, U)
            for _ in range(sweeps):
                blocks = [(np.hstack([self._contract_all(T[i][s], self._alist(i, s)) if b <= s else np.zeros((n, J))
                                      for i, b in enumerate(self.starts)]), 0.0) for s in range(S)]
                flat = self._irls(blocks, Y, rows, None if self.coef is None else np.concatenate(self.coef), off)
                self.coef = [flat[i * J:(i + 1) * J] for i in range(len(self.starts))]
                for b in range(S):
                    blocks = [None] * S
                    for s in range(b, S):
                        D, c = 0.0, 0.0
                        for i, st in enumerate(self.starts):
                            if st > s:
                                continue
                            if st <= b:
                                F = self._contract_free(T[i][s], self._alist(i, s), b - st)
                                D = D + np.einsum("mnj,j->nm", F, self.coef[i])
                            else:
                                c = c + self._contract_all(T[i][s], self._alist(i, s)) @ self.coef[i]
                        blocks[s] = (D, c)
                    self.a[b] = self._irls(blocks, Y, rows, self.a[b], off, eq=self.cfg.conserve and b > 0)
                    if b == 0:
                        tot = self.a[0].sum()
                        self.a[0] = self.a[0] / tot
                        self.coef = [c * tot if st == 0 else c for c, st in zip(self.coef, self.starts)]
                if X is not None:
                    _, C = self._loss(T, Y, rows, None)
                    G = np.zeros((S, X.shape[1]))
                    for s in range(S):
                        r = rows & ~np.isnan(Y[:, s])
                        G[s] = np.linalg.lstsq(X[r], Y[r, s] - np.log(np.maximum(C[r, s], 1e-9)), rcond=None)[0]
                    self.G, off = G, X @ G.T
                self.trace.append(self._loss(T, Y, rows, off)[0])
            if sat:
                for _ in range(3):
                    clocks = self._clock_update(T, kt, clocks)
                    T, kt = self._paths(c0, q, temp, clocks, U)
        self.clocks = clocks
        self.mse, _ = self._loss(T, Y, rows, off)
        return self

    def _warm(self, init):
        """Start from a fitted nested model; injections it lacks start at zero."""
        J = self.k_cls.size
        self.a = [a.copy() for a in init.a]
        old = {(k if isinstance(k, str) else k[1], st): c for k, st, c in zip(init.kinds, init.starts, init.coef)}
        self.coef = [old.get((k if isinstance(k, str) else k[1], st), np.zeros(J)).copy()
                     for k, st in zip(self.kinds, self.starts)]

    def predict_log(self, c0, q, temp, X=None, U=None, n_iter=8):
        S = self.cfg.n_stages
        clocks = [None] * S
        T, kt = self._paths(c0, q, temp, clocks, U)
        if self.cfg.capacity is not None and np.any(np.isfinite(self.cfg.capacity)):
            for _ in range(n_iter):
                clocks = self._clock_update(T, kt, clocks)
                T, kt = self._paths(c0, q, temp, clocks, U)
        C = np.column_stack([self._stage(T, s) for s in range(S)])
        P = np.log(np.maximum(C, 1e-9))
        if X is not None and self.G is not None:
            P = P + X @ self.G.T
        return P