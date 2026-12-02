"""
Fast polyphase resampling (replaces resampy, drops the numba dependency).

The filter mirrors resampy's "kaiser_fast" design (16 zero crossings,
roll-off 0.85, Kaiser beta 8.555) and the output length matches resampy
(floor(n * sr_out / sr_in)), so the rest of the pipeline sees the same sizes.
scipy's resample_poly runs the filter in C, which is several times cheaper
per chunk than resampy and needs no JIT warm-up.
"""

from __future__ import annotations

from functools import lru_cache
from math import gcd

import numpy as np
from scipy.signal import firwin, resample_poly

_NUM_ZEROS = 16
_ROLLOFF = 0.85
_BETA = 8.555


@lru_cache(maxsize=64)
def _ratio(sr_in: int, sr_out: int) -> tuple[int, int]:
    g = gcd(int(sr_in), int(sr_out))
    return int(sr_out) // g, int(sr_in) // g


@lru_cache(maxsize=64)
def _filter(up: int, down: int) -> np.ndarray:
    max_rate = max(up, down)
    half_len = _NUM_ZEROS * max_rate
    # NOTE: no `* up` here: resample_poly multiplies any filter (its own or a
    # user-supplied one) by `up` itself.
    h = firwin(2 * half_len + 1, _ROLLOFF / max_rate, window=("kaiser", _BETA))
    h.setflags(write=False)
    return h


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample a 1-D signal. Returns float64 like resampy did for float input."""
    if sr_in == sr_out:
        return x
    up, down = _ratio(sr_in, sr_out)
    y = resample_poly(np.asarray(x, dtype=np.float64), up, down, window=_filter(up, down))
    n_out = (x.shape[0] * int(sr_out)) // int(sr_in)
    return y[:n_out]
