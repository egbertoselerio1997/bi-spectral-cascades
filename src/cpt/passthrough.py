"""Completely monotone cascade pass-through (reference implementation of the proposed model).

A first-order reactive component with rate constant k (1/d at 20 degC) that crosses stage i with
residence-time distribution E_i survives with probability hat(E_i)(k theta^(T-20)), where hat(E_i)
is the Laplace transform of E_i. The result holds for any degree of micromixing because the
transport and first-order reaction are linear. A pollutant such as BOD is a mixture of components
with a reactivity distribution mu(dk), which may hold an inert atom at k = 0. The cumulative
pass-through after stage s is therefore

    Phi_s(t) = integral prod_{i<=s} hat(E_i)(k x_i(t)) mu(dk),   x_i(t) = theta^(T(t)-20) V_i / Q(t).

Each factor is completely monotone in x, and products and positive mixtures of completely monotone
functions are completely monotone. Phi_s is therefore completely monotone in any common Damkohler
multiplier. Discretising mu on a fixed k grid makes Phi_s linear in non-negative weights, so the
weights follow from non-negative least squares (NNLS). The temperature coefficient theta is
profiled over a one-dimensional grid (variable projection).

This module is verified on synthetic data only (tests/test_passthrough.py). It has not been fitted
to plant data. RESEARCH_TOPIC.md lists the steps for that work.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls


def laplace_rtd(s: np.ndarray, tau: np.ndarray, kind: str = "cstr", n: float = 1.0) -> np.ndarray:
    """Laplace transform of a residence-time distribution with mean tau, evaluated at s."""
    if kind == "cstr":
        return 1.0 / (1.0 + s * tau)
    if kind == "tis":
        return (1.0 + s * tau / n) ** (-n)
    if kind == "pfr":
        return np.exp(-s * tau)
    raise ValueError(f"unknown RTD kind {kind!r}")


def damkohler_args(T: np.ndarray, Q: np.ndarray, volumes: np.ndarray, theta: float) -> np.ndarray:
    """X[t, i] = theta^(T_t - 20) V_i / Q_t. Volumes in m3 and flow in m3/d give days."""
    T = np.asarray(T, float)
    Q = np.asarray(Q, float)
    return (theta ** (T - 20.0))[:, None] * np.asarray(volumes, float)[None, :] / Q[:, None]


def cascade_design(X: np.ndarray, k_grid: np.ndarray, stage: int, kinds, n_tanks=None) -> np.ndarray:
    """A[t, j] = prod_{i <= stage} hat(E_i)(k_j X[t, i]). Stage numbering starts at 1."""
    n_tanks = n_tanks or [1.0] * X.shape[1]
    A = np.ones((X.shape[0], k_grid.size))
    for i in range(stage):
        A *= laplace_rtd(k_grid[None, :], X[:, i:i + 1], kinds[i], n_tanks[i])
    return A


@dataclass
class CascadePassThrough:
    """Shared reactivity spectrum across a cascade of stages.

    k_grid holds the rate constants (1/d at 20 degC). A zero entry represents the inert fraction.
    The fit stacks all stages and shares one weight vector, which is the discretised mu.
    """

    volumes: np.ndarray
    kinds: tuple = ("cstr", "cstr", "cstr")
    n_tanks: tuple | None = None
    k_grid: np.ndarray = field(default_factory=lambda: np.r_[0.0, np.logspace(-3, 1, 25)])
    theta_grid: np.ndarray = field(default_factory=lambda: np.linspace(1.00, 1.10, 41))

    def _stacked(self, T, Q, theta, n_stages):
        X = damkohler_args(T, Q, self.volumes, theta)
        return [cascade_design(X, self.k_grid, s, self.kinds, self.n_tanks) for s in range(1, n_stages + 1)]

    def fit(self, T, Q, phi: np.ndarray) -> "CascadePassThrough":
        """phi[t, s-1] = C_s / C_0 is the observed cumulative pass-through. NaN entries are skipped."""
        phi = np.asarray(phi, float)
        best = None
        for theta in self.theta_grid:
            blocks = self._stacked(T, Q, theta, phi.shape[1])
            A = np.vstack([b[~np.isnan(phi[:, s])] for s, b in enumerate(blocks)])
            y = np.concatenate([phi[~np.isnan(phi[:, s]), s] for s in range(phi.shape[1])])
            w, res = nnls(A, y)
            if best is None or res < best[0]:
                best = (res, theta, w)
        self.rss_, self.theta_, self.weights_ = best[0] ** 2, best[1], best[2]
        return self

    def predict(self, T, Q, n_stages: int) -> np.ndarray:
        blocks = self._stacked(T, Q, self.theta_, n_stages)
        return np.column_stack([b @ self.weights_ for b in blocks])

    def apparent_rates(self, T, Q, n_stages: int) -> np.ndarray:
        """Mean rate constant of the material that survives each stage (sequential exponential tilting).

        Column 0 is the influent mean. Under a non-degenerate spectrum the columns decline.
        """
        blocks = [np.ones((len(np.atleast_1d(T)), self.k_grid.size))] + self._stacked(T, Q, self.theta_, n_stages)
        out = []
        for A in blocks:
            mass = A * self.weights_[None, :]
            out.append((mass @ self.k_grid) / np.maximum(mass.sum(axis=1), 1e-300))
        return np.column_stack(out)
