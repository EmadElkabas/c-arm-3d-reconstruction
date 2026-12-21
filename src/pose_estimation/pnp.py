import cv2
import numpy as np
from src.geometry.scene import CArmGeometry
from src.projection.projection import intrinsic_matrix, extrinsics


def estimate_pose_pnp(keypoints_D: np.ndarray, uv: np.ndarray,
                      geo: CArmGeometry, alpha: float, beta: float = 0.0):
    """Estimate the device pose (R_WD, t_WD) in the world frame.

    keypoints_D: (N,3) known 3D model points in the device frame [mm]
    uv:          (N,2) detected 2D keypoints [px]
    geo, alpha, beta: the projection geometry we ASSUME (known here).
    """
    K = intrinsic_matrix(geo)
    pts3d = np.ascontiguousarray(keypoints_D, dtype=np.float64)
    pts2d = np.ascontiguousarray(uv, dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(pts3d, pts2d, K, None,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise RuntimeError("solvePnP failed")
    # Polish with a few nonlinear refinement steps (minimizes reprojection error)
    rvec, tvec = cv2.solvePnPRefineLM(pts3d, pts2d, K, None, rvec, tvec)

    R_cD, _ = cv2.Rodrigues(rvec)
    t_cD = tvec.reshape(3)

    R, t = extrinsics(geo, alpha, beta)        # world -> camera
    R_WD = R.T @ R_cD                          # = R_C @ R_cD
    t_WD = R.T @ (t_cD - t)
    return R_WD, t_WD


def pose_error(R_est, t_est, R_true, t_true):
    """Rotation error [deg] and translation error [mm]."""
    cos_theta = (np.trace(R_est.T @ R_true) - 1) / 2
    rot_err = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
    trans_err = np.linalg.norm(t_est - t_true)
    return rot_err, trans_err