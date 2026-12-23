import csv
import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import intrinsic_matrix, projection_matrix
from src.triangulation.triangulate import triangulate_points
from src.calibration.wobble import smooth_wobble
from src.calibration.calibrate import calibrate, project_all, _nominal_cameras

geo, dev = CArmGeometry(), Device.synthetic()
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
X_W = place_device(dev, R_true, t_true)
K = intrinsic_matrix(geo)
AMPLITUDE_PX = 5.0
SEEDS = 20


def one_run(n_views, span_deg, sigma, seed):
    rng = np.random.default_rng(seed)
    alphas = np.deg2rad(np.linspace(-span_deg / 2, span_deg / 2, n_views))
    Rs, ts = _nominal_cameras(geo, alphas)
    shifts_true = smooth_wobble(n_views, AMPLITUDE_PX, rng)
    uv = project_all(X_W, Rs, ts, K, shifts_true)
    uv = uv + rng.normal(0.0, sigma, uv.shape)

    # BEFORE: triangulate with the nominal (wrong) geometry
    Ps = [projection_matrix(geo, a) for a in alphas]
    X_before = triangulate_points(Ps, [uv[v] for v in range(n_views)])
    err_before = np.linalg.norm(X_before - X_W, axis=1).mean()

    # AFTER: joint estimate of device pose + per-view detector shifts
    R, t, shifts, _ = calibrate(dev.keypoints_D, uv, geo, alphas)
    err_after = np.linalg.norm(place_device(dev, R, t) - X_W, axis=1).mean()

    shift_err = np.sqrt(((shifts - shifts_true) ** 2).sum(axis=1).mean())
    shift_scale = np.sqrt((shifts_true ** 2).sum(axis=1).mean())
    return err_before, err_after, shift_err, shift_scale


configs = [(40, 200), (10, 200), (10, 60)]
sigmas = [0.0, 0.5, 1.0]
rows = []
print(f"Wobble amplitude {AMPLITUDE_PX} px, zero-mean by construction; median of {SEEDS} seeds\n")
print(f"{'views':>5} {'span':>8} {'noise':>7} | {'3D err before':>13} {'3D err after':>13} | {'shift err':>10} {'wobble rms':>11}")
for n_views, span in configs:
    for sigma in sigmas:
        res = np.array([one_run(n_views, span, sigma, s) for s in range(SEEDS)])
        m = np.median(res, axis=0)
        rows.append([n_views, span, sigma, *m])
        print(f"{n_views:>5} {span:>4} deg {sigma:>4.1f} px | {m[0]:>10.3f} mm {m[1]:>10.3f} mm | {m[2]:>8.3f} px {m[3]:>9.3f} px")

with open("results/f_calibration.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["views", "span_deg", "noise_px", "err3d_before_mm", "err3d_after_mm",
                "shift_err_px", "wobble_rms_px"])
    w.writerows(rows)