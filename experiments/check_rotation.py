import numpy as np
from src.geometry.scene import rot_z

point = np.array([1.0, 0.0, 0.0])
R = rot_z(np.deg2rad(90))      # deg2rad converts degrees to radians
turned = R @ point             # @ means matrix multiplication

print("turned point:", np.round(turned, 6))