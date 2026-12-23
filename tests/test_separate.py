import numpy as np
from src.calibration.separate import separate
from src.calibration.wobble import smooth_wobble
from src.geometry.scene import CArmGeometry, Device, place_device, rot_x, rot_y, rot_z
from src.simulation.scan import breathing_motion, simulate_scan, static_pins


def test_noise_free_separation_with_pins():
    geo, dev, pins = CArmGeometry(), Device.synthetic(), static_pins()
    X = place_device(dev, rot_z(0.4) @ rot_y(-0.3) @ rot_x(0.2), np.array([5.0, -10.0, -30.0]))
    alphas = np.deg2rad(np.linspace(-100, 100, 20))
    wobble = smooth_wobble(20, 5.0, np.random.default_rng(0))
    breathing = breathing_motion(20, 5.0, 4)
    shifts, b, _ = separate(
        dev.keypoints_D, simulate_scan(X, geo, alphas, wobble, breathing), geo, alphas,
        pins - pins.mean(axis=0), simulate_scan(pins, geo, alphas, wobble))
    assert np.abs(shifts - wobble).max() < 0.1
    assert np.abs(b - breathing).max() < 0.1