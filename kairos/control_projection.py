"""Forward-looking control weights used for every comparison method.

When no control is measured at the query time, the control is projected
linearly in experimental hours from the two nearest visible times: interpolation
inside the visible range and endpoint-pair extrapolation outside it, so a weight
may be negative. `time_weights` returns these weights; `control_sample` resamples
the control cells of one visible time deterministically for single-cell data.
Only visible controls enter; no measurement at the query time is read.
"""
import hashlib
import numpy as np


def time_weights(visible, targets):
    """Row i holds the weights of the visible times that give targets[i].

    Interpolates between the bracketing visible times and extrapolates from the
    first or last pair outside the visible range (a weight may then be negative).
    """
    visible = np.asarray(visible, np.float64)
    if len(visible) < 2 or not np.all(np.diff(visible) > 0):
        raise ValueError('At least two strictly increasing visible times required')
    w = np.zeros((len(targets), len(visible)), np.float64)
    for i, t in enumerate(targets):
        j = int(np.clip(np.searchsorted(visible, t, side='right') - 1, 0, len(visible) - 2))
        alpha = (t - visible[j]) / (visible[j + 1] - visible[j])
        w[i, j], w[i, j + 1] = 1 - alpha, alpha
    return w


def control_sample(population, time, seed=1729, size=512):
    """Deterministic resample of the control cells at one visible time.

    The stream is keyed by (seed, time), so a visible time always yields the same
    cells regardless of the order in which times are requested.
    """
    key = int(hashlib.sha256(f'{seed}:{float(time):g}'.encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(key)
    return population[rng.integers(len(population), size=size)]


