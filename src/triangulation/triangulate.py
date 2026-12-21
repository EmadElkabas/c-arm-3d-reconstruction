import numpy as np


def triangulate_point(Ps, uvs) -> np.ndarray:
    """DLT triangulation of ONE 3D point.

    Ps:  list of V projection matrices
    uvs: list of V (u,v) image coordinates
    """
    if len(Ps) < 2:
        raise ValueError("Triangulation needs at least 2 views.")
    rows = []
    for P, (u, v) in zip(Ps, uvs):
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.array(rows)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def triangulate_points(Ps, uv_per_view) -> np.ndarray:
    """Triangulate N points.

    Ps:          list of V projection matrices
    uv_per_view: list of V arrays, each (N, 2); row i is keypoint i in that view
    returns (N, 3)
    """
    n = uv_per_view[0].shape[0]
    return np.array([
        triangulate_point(Ps, [uv[i] for uv in uv_per_view]) for i in range(n)
    ])