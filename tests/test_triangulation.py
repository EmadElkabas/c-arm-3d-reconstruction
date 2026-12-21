import numpy as np
import cv2
import pytest
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import projection_matrix, project_points
from src.triangulation.triangulate import triangulate_points, triangulate_point


def _scene():
    geo = CArmGeometry()
    dev = Device.synthetic()
    R = rot_z(0.4) @ rot_y(-0.3) @ rot_x(0.2)
    X_W = place_device(dev, R, np.array([5.0, -10.0, -30.0]))
    return geo, X_W


def test_noise_free_triangulation_is_exact():
    geo, X_W = _scene()
    angles = np.deg2rad([0.0, 40.0, 80.0])
    Ps = [projection_matrix(geo, a) for a in angles]
    uvs = [project_points(P, X_W) for P in Ps]
    X_est = triangulate_points(Ps, uvs)
    assert np.allclose(X_est, X_W, atol=1e-6)


def test_matches_opencv_for_two_views():
    geo, X_W = _scene()
    P1 = projection_matrix(geo, 0.0)
    P2 = projection_matrix(geo, np.deg2rad(60))
    uv1, uv2 = project_points(P1, X_W), project_points(P2, X_W)
    ours = triangulate_points([P1, P2], [uv1, uv2])
    X_h = cv2.triangulatePoints(P1, P2, uv1.T, uv2.T)
    theirs = (X_h[:3] / X_h[3]).T
    assert np.allclose(ours, theirs, atol=1e-4)


def test_single_view_is_rejected():
    geo, X_W = _scene()
    P = projection_matrix(geo, 0.0)
    with pytest.raises(ValueError):
        triangulate_point([P], [project_points(P, X_W)[0]])