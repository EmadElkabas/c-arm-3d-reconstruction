import numpy as np
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import (projection_matrix, perturbed_projection_matrix,
                                       project_points)
from src.triangulation.triangulate import triangulate_points

geo, dev = CArmGeometry(), Device.synthetic()
R_true = rot_z(np.deg2rad(25)) @ rot_y(np.deg2rad(-15)) @ rot_x(np.deg2rad(10))
X_W = place_device(dev, R_true, np.array([5.0, -10.0, -30.0]))
angles = np.deg2rad(np.linspace(0, 90, 10))
P_nom = [projection_matrix(geo, a) for a in angles]


def reconstruct(**perturb):
    P_true = [perturbed_projection_matrix(geo, a, **perturb) for a in angles]
    return triangulate_points(P_nom, [project_points(P, X_W) for P in P_true])


# 1) SOD error = uniform scaling about the isocenter
d = 10.0
X_est = reconstruct(d_sod=d)
s = geo.sod / (geo.sod + d)
print("SOD:  max |X_est - s*X_W| =", np.abs(X_est - s * X_W).max())
print("SOD:  max |X_est - X_W|   =", np.abs(X_est - X_W).max())

# 2) gantry angle error = rotation of the whole scene about Y
da = np.deg2rad(0.5)
X_est = reconstruct(d_alpha=da)
for sign in (+1, -1):
    X_rot = X_W @ rot_y(sign * da).T
    print(f"gantry: scene rotated by {sign:+d}*d_alpha -> max diff {np.abs(X_est - X_rot).max():.2e}")