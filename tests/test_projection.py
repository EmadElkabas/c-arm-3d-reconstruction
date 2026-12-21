import numpy as np
import cv2
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.projection.projection import (
    intrinsic_matrix, extrinsics, projection_matrix, project_points, perturbed_projection_matrix)


def test_isocenter_hits_image_center_for_any_angle():
    geo = CArmGeometry()
    K = intrinsic_matrix(geo)
    center = K[:2, 2]
    for a, b in [(0.0, 0.0), (0.5, 0.2), (-1.0, 0.3)]:
        P = projection_matrix(geo, a, b)
        uv = project_points(P, np.zeros((1, 3)))
        assert np.allclose(uv[0], center)


def test_magnification_matches_hand_calculation():
    geo = CArmGeometry()
    K = intrinsic_matrix(geo)
    P = projection_matrix(geo, 0.0)
    uv = project_points(P, np.array([[10.0, 0.0, 0.0]]))
    expected_du = (geo.sid / geo.pixel_spacing) * 10.0 / geo.sod   # 55.56 px
    assert np.isclose(uv[0, 0] - K[0, 2], expected_du)
    assert np.isclose(uv[0, 1], K[1, 2])


def test_matches_opencv_projectpoints():
    geo = CArmGeometry()
    dev = Device.synthetic()
    R_WD = rot_z(0.4) @ rot_y(-0.3) @ rot_x(0.2)
    X_W = place_device(dev, R_WD, np.array([5.0, -10.0, -30.0]))
    a, b = 0.6, 0.15
    ours = project_points(projection_matrix(geo, a, b), X_W)
    R, t = extrinsics(geo, a, b)
    rvec, _ = cv2.Rodrigues(R)
    cv_pts, _ = cv2.projectPoints(X_W, rvec, t.reshape(3, 1),
                                  intrinsic_matrix(geo), None)
    assert np.allclose(ours, cv_pts.reshape(-1, 2), atol=1e-6)


def test_one_view_cannot_tell_depth():
    # Two different 3D points on the same ray from the source
    # land on the SAME pixel. This is why single-view 3D is ambiguous.
    geo = CArmGeometry()
    S = geo.source_position(0.3)
    X1 = np.array([[8.0, -5.0, 20.0]])
    X2 = S + 0.8 * (X1 - S)               # same ray, different depth
    P = projection_matrix(geo, 0.3)
    assert not np.allclose(X1, X2)
    assert np.allclose(project_points(P, X1), project_points(P, X2))

def test_zero_perturbation_equals_nominal():
    geo = CArmGeometry()
    P0 = projection_matrix(geo, 0.4, 0.1)
    P1 = perturbed_projection_matrix(geo, 0.4, 0.1)
    assert np.allclose(P0, P1)


def test_detector_shift_moves_isocenter_pixel():
    geo = CArmGeometry()
    K = intrinsic_matrix(geo)
    P = perturbed_projection_matrix(geo, 0.4, du=7.0, dv=-3.0)
    uv = project_points(P, np.zeros((1, 3)))
    assert np.allclose(uv[0], K[:2, 2] + [7.0, -3.0])