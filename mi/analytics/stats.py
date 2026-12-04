"""Shared statistics helpers (pure numpy/pandas)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_percentile(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Percentile (0-100) of each value within its trailing window."""
    def _rank(a: np.ndarray) -> float:
        a = a[~np.isnan(a)]
        if len(a) < min_periods:
            return np.nan
        return float((a <= a[-1]).mean() * 100)

    return s.rolling(window, min_periods=min_periods).apply(_rank, raw=True)


def erf(x: pd.Series) -> pd.Series:
    """Vectorised error function (Abramowitz-Stegun 7.1.26, |err| < 1.5e-7)."""
    a = x.to_numpy(dtype=float)
    sign = np.sign(a)
    a = np.abs(a)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return pd.Series(sign * (1 - poly * np.exp(-a * a)), index=x.index)
