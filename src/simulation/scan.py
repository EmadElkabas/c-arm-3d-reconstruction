import numpy as np
from src.geometry.scene import CArmGeometry
from src.projection.projection import projection_matrix, project_points

BREATHING_AXIS = np.array([0.0, 1.0, 0.0])   # head-foot direction (world Y)


def static_pins() -> np.ndarray:
    """Four synthetic marker pins that never move, world frame [mm]."""
    return np.array([[-20.0, 30.0, 20.0],
                     [ -8.0, 32.0, 24.0],
                     [-18.0, 44.0, 16.0],
                     [ -6.0, 45.0, 28.0]])


def breathing_motion(n_views: int, amplitude_mm: float, n_cycles: float) -> np.ndarray:
    """Device displacement per view [mm], zero mean, shape (V,)."""
    s = np.linspace(0.0, 1.0, n_views)
    b = amplitude_mm * np.sin(2 * np.pi * n_cycles * s)
    return b - b.mean()


def simulate_scan(X_W, geo: CArmGeometry, alphas, shifts, motion=None,
                  sigma=0.0, rng=None) -> np.ndarray:
    """Simulate keypoints for a whole scan, shape (V, N, 2) [px].

    shifts: (V, 2) detector shift per view [px]        = gantry wobble
    motion: (V,) displacement along BREATHING_AXIS [mm] = breathing
    """
    if motion is None:
        motion = np.zeros(len(alphas))
    views = []
    for alpha, shift, b in zip(alphas, shifts, motion):
        P = projection_matrix(geo, alpha)
        views.append(project_points(P, X_W + b * BREATHING_AXIS) + shift)
    uv = np.array(views)
    if sigma > 0:
        if rng is None:
            raise ValueError("Pass a seeded rng when sigma > 0.")
        uv = uv + rng.normal(0.0, sigma, uv.shape)
    return uv
def random_pins(n_pins: int, spread_mm: float, rng) -> np.ndarray:
    """Random pins around a fixed centre; spread = RMS distance to it [mm]."""
    center = np.array([-13.0, 38.0, 22.0])
    if n_pins == 1:
        return center[None, :]
    X = rng.normal(size=(n_pins, 3))
    X -= X.mean(axis=0)
    X *= spread_mm / np.sqrt((X ** 2).sum(axis=1).mean())
    return center + X