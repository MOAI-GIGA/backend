import numpy as np
import pandas as pd
from typing import Optional


def robust_minmax(s: pd.Series, cap_q: float = 0.99, fillna: Optional[float] = None) -> pd.Series:
    """
    Robust min-max scaling to [0,1] using quantile clipping.
    """
    x = s.astype(float).copy()
    if fillna is not None:
        x = x.fillna(fillna)

    lo = np.nanpercentile(x.values, (1 - cap_q) * 100)
    hi = np.nanpercentile(x.values, cap_q * 100)

    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return pd.Series(np.zeros(len(x)), index=s.index, dtype=float)

    y = (x - lo) / (hi - lo)
    y = np.clip(y, 0.0, 1.0)
    return pd.Series(y, index=s.index, dtype=float)