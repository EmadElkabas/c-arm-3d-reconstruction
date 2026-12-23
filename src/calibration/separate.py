import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from src.calibration.calibrate import rigid_fit
from src.projection.projection import extrinsics, intrinsic_matrix, projection_matrix
from src.simulation.scan import BREATHING_AXIS
from src.triangulation.triangulate import triangulate_points


def _place(pose, model):
    """pose = [rotation vector (3), translation (3)]."""
    return Rotation.from_rotvec(pose[:3]).apply(model) + pose[3:]


def _project(X, Rs, ts, K, shifts):
    """Project X (V, N, 3), one point set per view, to pixels (V, N, 2)."""
    Xc = np.einsum("vij,vnj->vni", Rs, X) + ts[:, None, :]
    u = K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2]
    v = K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2]
    return np.stack([u, v], axis=-1) + shifts[:, None, :]


def separate(device_model, uv_device, geo, alphas,
             pin_model=None, uv_pins=None, gauge_weight=100.0):
    """Estimate wobble (V, 2) [px] and breathing (V,) [mm] together.

    Returns (shifts, breathing, reprojection RMS in px).
    """
    V = len(alphas)
    use_pins = pin_model is not None
    K = intrinsic_matrix(geo)
    cams = [extrinsics(geo, a) for a in alphas]
    Rs, ts = np.array([c[0] for c in cams]), np.array([c[1] for c in cams])
    Ps = [projection_matrix(geo, a) for a in alphas]

    def initial_pose(model, uv):
        R, t = rigid_fit(model, triangulate_points(Ps, list(uv)))
        return np.concatenate([Rotation.from_matrix(R).as_rotvec(), t])

    def unpack(q):
        return q[6:6 + 2 * V].reshape(V, 2), q[6 + 2 * V:6 + 3 * V]

    def pixel_residuals(q):
        shifts, b = unpack(q)
        X_dev = _place(q[:6], device_model)[None] + b[:, None, None] * BREATHING_AXIS
        r = [(_project(X_dev, Rs, ts, K, shifts) - uv_device).ravel()]
        if use_pins:                       # the pins get wobble, but no breathing
            X_pin = np.repeat(_place(q[-6:], pin_model)[None], V, axis=0)
            r.append((_project(X_pin, Rs, ts, K, shifts) - uv_pins).ravel())
        return np.concatenate(r)

    def residuals(q):
        shifts, b = unpack(q)
        gauge = gauge_weight * np.append(shifts.mean(axis=0), b.mean())
        return np.concatenate([pixel_residuals(q), gauge])

    q0 = [initial_pose(device_model, uv_device), np.zeros(3 * V)]
    if use_pins:
        q0.append(initial_pose(pin_model, uv_pins))
    sol = least_squares(residuals, np.concatenate(q0), x_scale="jac",
                        ftol=1e-10, xtol=1e-10, gtol=1e-10)
    shifts, b = unpack(sol.x)
    return shifts, b, np.sqrt(np.mean(pixel_residuals(sol.x) ** 2))