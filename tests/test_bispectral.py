"""Numerical checks of the bi-spectral cascade.

1. The path-tensor contraction equals a direct stage-by-stage simulation of the two mixtures.
2. The exact daily integrator matches a fine Euler integration of the class equation.
3. Block-coordinate estimation never increases the training loss and recovers a known cascade from
   noisy synthetic data.
4. The steady pass-through is completely monotone in the load multiplier up to order four.
5. The saturation clock converges to the fixed point phi = 1 / (1 + D(phi) / R).

Run with python tests/test_bispectral.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpt.bispectral import TAU_GRID, BiConfig, BiSpectralCascade  # noqa: E402
from cpt.dynamics import _cstr_stage  # noqa: E402
from cpt.model import K_GRID  # noqa: E402

THETA = 1.05
W_TRUE = np.zeros(K_GRID.size)
W_TRUE[0], W_TRUE[9] = 0.15, 0.85
A_TRUE = [np.array([0, 0, 1.0, 0, 0, 0]), np.array([0, 0, 0, 0.7, 0, 0.3]), np.array([0, 0, 0, 0.9, 0, 0])]


def drivers(n=900, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.8 * e[i - 1] + 0.1 * rng.normal()
    c0 = 200.0 * np.exp(0.3 * np.sin(2 * np.pi * t / 365) + e)
    q = 1e4 * np.exp(0.15 * np.sin(2 * np.pi * t / 180 + 1) + 0.05 * rng.normal(size=n))
    temp = 22.0 + 6.0 * np.sin(2 * np.pi * t / 365)
    return c0, q, temp


def direct(c0, q, temp, w, a, q_ref):
    kt = THETA ** (temp - 20.0)
    u, out = np.outer(c0, w), []
    for s in range(3):
        u = sum(a[s][m] * _cstr_stage(u, q / (TAU_GRID[m] * q_ref), kt, K_GRID) for m in range(TAU_GRID.size))
        out.append(u.sum(1))
    return np.column_stack(out)


def model_with(w, a, q_ref, capacity=None):
    m = BiSpectralCascade(BiConfig(theta=THETA, capacity=capacity), q_ref)
    m._setup(None)
    m.coef, m.a = [w.copy()], [x.copy() for x in a]
    return m


def test_contraction():
    c0, q, temp = drivers(300)
    m = model_with(W_TRUE, A_TRUE, q.mean())
    err = np.abs(m.predict_log(c0, q, temp) - np.log(direct(c0, q, temp, W_TRUE, A_TRUE, q.mean()))).max()
    assert err < 1e-10, err
    print(f"contraction max abs log error {err:.2e}")


def test_integrator():
    rng = np.random.default_rng(1)
    n, sub = 40, 4000
    u, r, kt = 100 * np.exp(rng.normal(0, 0.3, n)), np.exp(rng.normal(-1, 0.5, n)), np.exp(rng.normal(0, 0.2, n))
    k = 0.7
    exact = _cstr_stage(u[:, None], r, kt, np.array([k]))[:, 0]
    c, h, euler = r[0] * u[0] / (r[0] + k * kt[0]), 1.0 / sub, np.empty(n)
    for t in range(n):
        acc = 0.0
        for _ in range(sub):
            c += h * (r[t] * (u[t] - c) - k * kt[t] * c)
            acc += c
        euler[t] = acc / sub
    err = np.abs(exact / euler - 1).max()
    assert err < 1e-3, err
    print(f"integrator max relative error {err:.2e}")


def fitted_synthetic():
    c0, q, temp = drivers()
    rng = np.random.default_rng(2)
    C = direct(c0, q, temp, W_TRUE, A_TRUE, q.mean())
    Y = np.log(C) + rng.normal(0, 0.1, C.shape)
    Y[rng.random(C.shape) < 0.2] = np.nan
    rows = np.arange(len(c0)) < 600
    rows[:60] = False
    m = BiSpectralCascade(BiConfig(theta=THETA), q.mean()).fit(c0, q, temp, Y, rows)
    return m, c0, q, temp, C


def test_estimation():
    m, c0, q, temp, C = fitted_synthetic()
    tr = np.array(m.trace)
    assert np.all(np.diff(tr) <= 1e-9 * tr[:-1]), tr
    P = m.predict_log(c0, q, temp)
    oos = np.sqrt(np.mean((P[600:] - np.log(C[600:])) ** 2, 0))
    assert np.all(oos < 0.03), oos
    print(f"loss trace {tr[0]:.5f} -> {tr[-1]:.5f}; out-of-sample error to truth {np.round(oos, 4)}")
    return m


def test_complete_monotonicity(m=None):
    m = m or fitted_synthetic()[0]
    tau, h = TAU_GRID, 0.02
    x = np.arange(0.0, 6.0, h)
    for s in range(3):
        phi = sum(m.w[j] * np.prod([(1.0 / (1.0 + K_GRID[j] * x[:, None] * tau[None, :])) @ m.a[r]
                                    for r in range(s + 1)], axis=0) for j in range(K_GRID.size))
        for order in range(1, 5):
            d = np.diff(phi, order) * (-1) ** order
            assert d.min() > -1e-12, (s, order, d.min())
    print("steady pass-through completely monotone to order 4 at every stage")


def test_saturation_fixed_point():
    c0, q, temp = drivers(300)
    R = 30.0
    m = model_with(W_TRUE, A_TRUE, q.mean(), capacity=(np.inf, R, np.inf))
    clocks = [None] * 3
    T, kt = m._paths(c0, q, temp, clocks)
    for _ in range(40):
        clocks = m._clock_update(T, kt, clocks)
        T, kt = m._paths(c0, q, temp, clocks)
    target = 1.0 / (1.0 + m._removal(T, kt, 1) / R)
    gap = np.abs(clocks[1] - target).max()
    assert gap < 1e-6, gap
    print(f"saturation clock fixed-point residual {gap:.2e}, clock range {clocks[1].min():.3f}-{clocks[1].max():.3f}")


if __name__ == "__main__":
    test_contraction()
    test_integrator()
    fitted = test_estimation()
    test_complete_monotonicity(fitted)
    test_saturation_fixed_point()
    print("all bi-spectral checks passed")
