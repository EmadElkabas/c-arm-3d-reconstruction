import numpy as np
from src.geometry.scene import CArmGeometry
from src.projection.projection import projection_matrix, project_points
from src.simulation.scan import breathing_motion, simulate_scan, static_pins

GEO = CArmGeometry()
ALPHAS = np.deg2rad([-60.0, 0.0, 60.0])


def test_breathing_has_zero_mean():
    assert np.isclose(breathing_motion(37, 5.0, 4).mean(), 0.0)


def test_ideal_scan_equals_plain_projection():
    uv = simulate_scan(static_pins(), GEO, ALPHAS, np.zeros((3, 2)))
    for v, a in enumerate(ALPHAS):
        assert np.allclose(uv[v], project_points(projection_matrix(GEO, a), static_pins()))


def test_wobble_moves_all_points_equally():
    shifts = np.array([[1.0, -2.0], [0.0, 3.0], [-4.0, 5.0]])
    ideal = simulate_scan(static_pins(), GEO, ALPHAS, np.zeros((3, 2)))
    moved = simulate_scan(static_pins(), GEO, ALPHAS, shifts)
    assert np.allclose(moved - ideal, shifts[:, None, :])


def test_1mm_breathing_at_isocenter_matches_hand_calculation():
    origin = np.zeros((1, 3))
    ideal = simulate_scan(origin, GEO, ALPHAS, np.zeros((3, 2)))
    moved = simulate_scan(origin, GEO, ALPHAS, np.zeros((3, 2)), motion=np.ones(3))
    expected = GEO.sid / GEO.pixel_spacing / GEO.sod      # 5.56 px
    assert np.allclose((moved - ideal)[:, 0], [0.0, expected])

def test_random_pins_have_requested_spread():
    from src.simulation.scan import random_pins
    X = random_pins(6, 10.0, np.random.default_rng(0))
    d2 = ((X - X.mean(axis=0)) ** 2).sum(axis=1)
    assert X.shape == (6, 3)
    assert np.isclose(np.sqrt(d2.mean()), 10.0)