import numpy as np
from dataclasses import replace
from src.geometry.scene import CArmGeometry


def intrinsic_matrix(geo: CArmGeometry) -> np.ndarray:
    """K: converts camera-frame ratios into detector pixels."""
    f = geo.sid / geo.pixel_spacing           # focal length in pixels
    w, h = geo.det_size_px
    cx, cy = (w - 1) / 2, (h - 1) / 2         # image center
    return np.array([[f, 0, cx],
                     [0, f, cy],
                     [0, 0, 1.0]])


def extrinsics(geo: CArmGeometry, alpha: float, beta: float = 0.0):
    """R, t such that X_cam = R @ X_world + t. Camera center = X-ray source."""
    R_C = geo.rotation(alpha, beta)
    S = geo.source_position(alpha, beta)
    R = R_C.T
    t = -R @ S
    return R, t


def projection_matrix(geo: CArmGeometry, alpha: float, beta: float = 0.0) -> np.ndarray:
    """3x4 matrix P = K [R | t]."""
    K = intrinsic_matrix(geo)
    R, t = extrinsics(geo, alpha, beta)
    return K @ np.hstack([R, t[:, None]])


def project_points(P: np.ndarray, X_W: np.ndarray) -> np.ndarray:
    """Project (N,3) world points to (N,2) detector pixel coordinates."""
    X_h = np.hstack([X_W, np.ones((len(X_W), 1))])   # homogeneous coordinates
    x = X_h @ P.T                                     
    if np.any(x[:, 2] <= 0):
        raise ValueError("A point is behind the X-ray source.")
    return x[:, :2] / x[:, 2:3]                       

def perturbed_projection_matrix(geo: CArmGeometry, alpha: float, beta: float = 0.0,
                                d_alpha: float = 0.0, d_beta: float = 0.0,
                                d_sid: float = 0.0, d_sod: float = 0.0,
                                du: float = 0.0, dv: float = 0.0) -> np.ndarray:
    """Projection matrix of the TRUE (perturbed) geometry.

    d_alpha, d_beta [rad]: gantry angle errors
    d_sid, d_sod [mm]:     distance errors
    du, dv [px]:           detector shift in its own plane
    """
    g = replace(geo, sid=geo.sid + d_sid, sod=geo.sod + d_sod)
    K = intrinsic_matrix(g)
    K[0, 2] += du
    K[1, 2] += dv
    R, t = extrinsics(g, alpha + d_alpha, beta + d_beta)
    return K @ np.hstack([R, t[:, None]])