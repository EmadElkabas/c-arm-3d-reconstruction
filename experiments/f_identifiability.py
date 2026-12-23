# experiments/f_identifiability.py
import numpy as np
from scipy.spatial.transform import Rotation
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import intrinsic_matrix
from src.calibration.calibrate import project_all, residuals, _nominal_cameras

geo, dev = CArmGeometry(), Device.synthetic()
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
K = intrinsic_matrix(geo)


def jacobian(theta, args, eps=1e-6):
    cols = []
    for i in range(len(theta)):
        d = np.zeros_like(theta); d[i] = eps
        cols.append((residuals(theta + d, *args) - residuals(theta - d, *args)) / (2 * eps))
    return np.array(cols).T


print("Unknowns: device pose (6) + one detector shift (du, dv) per view.")
print("Column-normalised Jacobian singular values: ~1 = well determined, ~0 = confounded.\n")
print(f"{'views':>5} {'span':>8} {'unknowns':>9} | {'#sv<0.02':>8} {'#sv<0.1':>8} | smallest 4 singular values")
for V, span in [(40, 200), (40, 60), (8, 200), (3, 60), (2, 60), (1, 0)]:
    alphas = np.deg2rad(np.linspace(-span / 2, span / 2, V)) if V > 1 else np.array([0.0])
    Rs, ts = _nominal_cameras(geo, alphas)
    uv = project_all(place_device(dev, R_true, t_true), Rs, ts, K, np.zeros((V, 2)))
    theta = np.concatenate([Rotation.from_matrix(R_true).as_rotvec(), t_true, np.zeros(2 * V)])
    J = jacobian(theta, (dev.keypoints_D, uv, Rs, ts, K, 100.0))   # gauge_weight = 0: no fix
    sv = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
    print(f"{V:>5} {span:>4} deg {J.shape[1]:>9} | {(sv < 0.02).sum():>8} {(sv < 0.1).sum():>8} | {np.round(sv[-4:], 3)}")