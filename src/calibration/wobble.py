import numpy as np


def smooth_wobble(n_views: int, amplitude_px: float, rng, n_harmonics: int = 3) -> np.ndarray:
    """Smooth random per-view detector shift (du, dv) in pixels, shape (n_views, 2).

    Built from a few low-frequency sinusoids along the orbit, so neighbouring
    views have similar errors (like slow gantry flex), not independent noise.
    The mean over the views is removed (the static part of the geometry is assumed
    to be calibrated offline), then the result is scaled so that its largest
    absolute value equals amplitude_px.
    """
    s = np.linspace(0.0, 1.0, n_views)
    out = np.zeros((n_views, 2))
    for axis in range(2):
        for k in range(1, n_harmonics + 1):
            a = rng.normal() / k
            phi = rng.uniform(0, 2 * np.pi)
            out[:, axis] += a * np.sin(2 * np.pi * k * s + phi)
    out -= out.mean(axis=0)
    return out * (amplitude_px / np.abs(out).max())