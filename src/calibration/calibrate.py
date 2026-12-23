import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.geometry.scene import CArmGeometry
from src.projection.projection import intrinsic_matrix, extrinsics, projection_matrix
from src.triangulation.triangulate import triangulate_points


def rigid_fit(A: np.ndarray, B: np.ndarray):
    """Kabsch: find R, t with B ~ A @ R.T + t (least squares, no scaling)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _nominal_cameras(geo, alphas):
    Rs, ts = [], []
    for a in alphas:
        R, t = extrinsics(geo, a)
        Rs.append(R); ts.append(t)
    return np.array(Rs), np.array(ts)


def project_all(X_W, Rs, ts, K, shifts):
    """X_W (N,3) -> (V,N,2) pixels. shifts (V,2) move the principal point per view."""
    Xc = np.einsum("vij,nj->vni", Rs, X_W) + ts[:, None, :]
    u = K[0, 0] * Xc[..., 0] / Xc[..., 2] + K[0, 2] + shifts[:, 0:1]
    v = K[1, 1] * Xc[..., 1] / Xc[..., 2] + K[1, 2] + shifts[:, 1:2]
    return np.stack([u, v], axis=-1)


def _unpack(theta, n_views):
    R = Rotation.from_rotvec(theta[:3]).as_matrix()
    t = theta[3:6]
    shifts = theta[6:].reshape(n_views, 2)
    return R, t, shifts


def residuals(theta, keypoints_D, uv_obs, Rs, ts, K, gauge_weight):
    V = uv_obs.shape[0]
    R, t, shifts = _unpack(theta, V)
    X_W = keypoints_D @ R.T + t
    r = (project_all(X_W, Rs, ts, K, shifts) - uv_obs).ravel()
    if gauge_weight > 0:   # pin the MEAN shift to zero (see identifiability below)
        r = np.concatenate([r, gauge_weight * shifts.mean(axis=0)])
    return r


def initial_pose(keypoints_D, uv_obs, geo, alphas):
    """Triangulate with the nominal geometry, then fit the rigid device model."""
    Ps = [projection_matrix(geo, a) for a in alphas]
    X_tri = triangulate_points(Ps, [uv_obs[v] for v in range(len(alphas))])
    return rigid_fit(keypoints_D, X_tri)


def calibrate(keypoints_D, uv_obs, geo: CArmGeometry, alphas, gauge_weight=100.0):
    """Jointly estimate the device pose (6) and a detector shift per view (2V).

    uv_obs: (V, N, 2) detected keypoints, one row of N per view.
    """
    V = len(alphas)
    K = intrinsic_matrix(geo)
    Rs, ts = _nominal_cameras(geo, alphas)
    R0, t0 = initial_pose(keypoints_D, uv_obs, geo, alphas)
    theta0 = np.concatenate([Rotation.from_matrix(R0).as_rotvec(), t0, np.zeros(2 * V)])
    sol = least_squares(residuals, theta0, x_scale="jac",
                        args=(keypoints_D, uv_obs, Rs, ts, K, gauge_weight))
    R, t, shifts = _unpack(sol.x, V)
    return R, t, shifts, sol