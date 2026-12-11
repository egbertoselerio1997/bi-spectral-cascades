"""NaN-aware scores used by every analysis script."""
from __future__ import annotations

import numpy as np


def _ok(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return y, p, ~np.isnan(y) & ~np.isnan(p)


def r2(y, p) -> float:
    """Coefficient of determination against the mean of the scored observations."""
    y, p, m = _ok(y, p)
    return float(1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))


def rmse(y, p) -> float:
    y, p, m = _ok(y, p)
    return float(np.sqrt(np.mean((y[m] - p[m]) ** 2)))
