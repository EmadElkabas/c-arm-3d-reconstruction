import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points
from src.triangulation.triangulate import triangulate_points

rng = np.random.default_rng(42)
geo, dev = CArmGeometry(), Device.synthetic()
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
t_true = np.array([5.0, -10.0, -30.0])
X_W = place_device(dev, R_true, t_true)
SIGMA = 1.0      # detector noise in pixels
TRIALS = 200


def median_error(angles_deg):
    Ps = [projection_matrix(geo, np.deg2rad(a)) for a in angles_deg]
    clean = [project_points(P, X_W) for P in Ps]
    errs = []
    for _ in range(TRIALS):
        noisy = [uv + rng.normal(0.0, SIGMA, uv.shape) for uv in clean]
        X_est = triangulate_points(Ps, noisy)
        errs.append(np.linalg.norm(X_est - X_W, axis=1).mean())   # mean over keypoints
    return np.median(errs)


print(f"Noise = {SIGMA} px. Median over {TRIALS} trials of the mean 3D error [mm]\n")

print("Two views, different angular separation:")
for sep in [2, 5, 10, 20, 40, 60, 90]:
    print(f"  views at 0 and {sep:>2} deg -> {median_error([0, sep]):7.3f} mm")

print("\nMore views, spread over 0..90 degrees:")
for n in [2, 3, 5, 10, 20]:
    angles = np.linspace(0, 90, n)
    print(f"  {n:>2} views -> {median_error(angles):7.3f} mm")