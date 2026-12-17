from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def rot_x(a: float) -> np.ndarray:
    """Rotation by angle a (radians) around the X axis."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])


def rot_y(a: float) -> np.ndarray:
    """Rotation by angle a (radians) around the Y axis."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    """Rotation by angle a (radians) around the Z axis."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])

@dataclass(frozen=True)
class Device:
    """A rigid device. Keypoints are in the device's own frame D (mm)."""
    keypoints_D: np.ndarray  # shape (N, 3)

    @staticmethod
    def synthetic() -> "Device":
        # A bent shaft with two side markers. The shape is deliberately
        # asymmetric and non-flat, so its pose is unambiguous later.
        pts = np.array([
            [  0.0,   0.0,   0.0],   # proximal marker
            [  0.0,   0.0,  20.0],
            [  0.0,   0.0,  40.0],
            [  0.0,   0.0,  60.0],   # end of straight shaft
            [ 10.0,   0.0,  70.0],   # bend
            [ 18.0,   5.0,  74.0],   # tip
            [-12.0,   8.0,  15.0],   # side marker 1
            [  9.0, -10.0,  30.0],   # side marker 2
        ])
        return Device(pts)


@dataclass(frozen=True)
class CArmGeometry:
    """C-arm geometry. Lengths in mm. World frame origin = isocenter.

    At zero rotation: source at (0, 0, -sod), detector center at
    (0, 0, sid - sod), and the beam points along +Z.
    """
    sod: float = 600.0
    sid: float = 1000.0
    det_size_px: tuple = (1024, 1024)   # (width, height) in pixels
    pixel_spacing: float = 0.3          # mm per detector pixel

    def rotation(self, alpha: float, beta: float = 0.0) -> np.ndarray:
        """alpha: turn around Y (orbital). beta: turn around X (tilt)."""
        return rot_x(beta) @ rot_y(alpha)

    def source_position(self, alpha: float, beta: float = 0.0) -> np.ndarray:
        return self.rotation(alpha, beta) @ np.array([0.0, 0.0, -self.sod])

    def detector_center(self, alpha: float, beta: float = 0.0) -> np.ndarray:
        return self.rotation(alpha, beta) @ np.array([0.0, 0.0, self.sid - self.sod])


def place_device(device: Device, R_WD: np.ndarray, t_WD: np.ndarray) -> np.ndarray:
    """Put the device into the world: X_W = R * X_D + t  (for every keypoint)."""
    return device.keypoints_D @ R_WD.T + t_WD