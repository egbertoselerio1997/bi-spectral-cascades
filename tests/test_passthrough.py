"""Numerical checks of the cascade pass-through model on synthetic data.

Run with `python -m pytest tests` or directly with `python tests/test_passthrough.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpt.passthrough import CascadePassThrough, cascade_design, damkohler_args  # noqa: E402

VOLUMES = np.array([3.0e5, 6.0e5, 4.0e5])
THETA = 1.035
INERT = 0.10


def _synthetic(n: int, seed: int):
    rng = np.random.default_rng(seed)
    T = rng.uniform(13, 34, n)
    Q = rng.uniform(6.0e4, 1.3e5, n)
    k = np.logspace(-5, np.log10(50), 4000)
    dk = np.gradient(k)
    w = stats.gamma(a=1.5, scale=0.25 / 1.5).pdf(k) * dk
    w *= (1 - INERT) / w.sum()
    X = damkohler_args(T, Q, VOLUMES, THETA)
    kinds = ("cstr",) * 3
    phi = np.column_stack([INERT + cascade_design(X, k, s, kinds) @ w for s in (1, 2, 3)])
    return T, Q, phi


def test_single_atom_matches_closed_form():
    T = np.array([20.0, 25.0])
    Q = np.array([8.0e4, 1.0e5])
    X = damkohler_args(T, Q, VOLUMES, THETA)
    A = cascade_design(X, np.array([0.3]), 3, ("cstr",) * 3)
    expected = np.prod(1.0 / (1.0 + 0.3 * X), axis=1)
    assert np.allclose(A[:, 0], expected)


def test_recovers_gamma_spectrum_out_of_sample():
    T, Q, phi = _synthetic(400, 0)
    model = CascadePassThrough(VOLUMES, theta_grid=np.linspace(1.00, 1.07, 29)).fit(T, Q, phi)
    T2, Q2, phi2 = _synthetic(400, 1)
    err = np.abs(model.predict(T2, Q2, 3) - phi2).max()
    assert err < 0.01, err
    assert abs(model.theta_ - THETA) <= 0.0025 + 1e-9, model.theta_
    assert abs(model.weights_[0] - INERT) < 0.03, model.weights_[0]


def test_noisy_fit_is_stable():
    T, Q, phi = _synthetic(600, 2)
    rng = np.random.default_rng(3)
    noisy = phi * np.exp(rng.normal(0, 0.05, phi.shape))
    model = CascadePassThrough(VOLUMES, theta_grid=np.linspace(1.00, 1.07, 29)).fit(T, Q, noisy)
    T2, Q2, phi2 = _synthetic(400, 4)
    assert np.abs(model.predict(T2, Q2, 3) - phi2).max() < 0.03
    assert abs(model.theta_ - THETA) < 0.01


def test_complete_monotonicity_and_tilting():
    T, Q, phi = _synthetic(400, 5)
    model = CascadePassThrough(VOLUMES, theta_grid=np.linspace(1.00, 1.07, 29)).fit(T, Q, phi)
    c = np.linspace(0.2, 3.0, 60)
    X = c[:, None] * VOLUMES[None, :] / 1.0e5
    f = cascade_design(X, model.k_grid, 3, model.kinds) @ model.weights_
    for order in range(1, 5):
        d = np.diff(f, n=order) * (-1) ** order
        assert d.min() > -1e-12, (order, d.min())
    rates = model.apparent_rates(np.array([22.0]), np.array([9.0e4]), 3)[0]
    assert np.all(np.diff(rates) < 0), rates


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: passed")
