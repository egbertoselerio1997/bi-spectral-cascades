"""Dynamic reactivity-class cascade simulator.

Each reactivity class j (rate constant k_j at 20 degC) moves through a cascade of completely mixed
stages with time-varying flow Q(t) and temperature T(t):

    dc_{s,j}/dt = (Q/V_s) (c_{s-1,j} - c_{s,j}) - k_j theta^(T-20) c_{s,j}.

Inputs are piecewise constant over each day. The integrator is exact for that forcing and returns the
day-averaged concentration, which matches a daily composite sample. The class responses are linear
in the influent, so the stage effluent is a non-negative combination of class responses.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _cstr_stage(u, r, kt, k):
    n_t, n_k = u.shape
    out = np.empty((n_t, n_k))
    c = np.empty(n_k)
    for j in range(n_k):
        a0 = r[0] + k[j] * kt[0]
        c[j] = r[0] * u[0, j] / a0
    for t in range(n_t):
        for j in range(n_k):
            a = r[t] + k[j] * kt[t]
            e = np.exp(-a)
            css = r[t] * u[t, j] / a
            out[t, j] = css + (c[j] - css) * (1.0 - e) / a
            c[j] = css + (c[j] - css) * e
    return out


def class_responses(c0: np.ndarray, q: np.ndarray, temp: np.ndarray, volumes, k_grid: np.ndarray,
                    theta: float, n_stages: int | None = None, clocks=None) -> list[np.ndarray]:
    """Return [A_1, ..., A_S], where A_s[t, j] is the day-mean stage-s concentration of class j.

    c0 is the influent concentration (gap-free), q the flow in m3/d, temp in degC and volumes in m3.
    Each column starts as the full influent concentration, so the weights are influent fractions.
    clocks is an optional list of per-stage daily multipliers phi_s(t) in (0, 1] that slow every
    class by the same factor (shared saturation).
    """
    volumes = np.asarray(volumes, float)
    n_stages = n_stages or volumes.size
    kt = theta ** (np.asarray(temp, float) - 20.0)
    u = np.repeat(np.asarray(c0, float)[:, None], k_grid.size, axis=1)
    out = []
    for s in range(n_stages):
        kts = kt if clocks is None or clocks[s] is None else kt * clocks[s]
        u = _cstr_stage(u, np.asarray(q, float) / volumes[s], kts, k_grid.astype(float))
        out.append(u)
    return out
