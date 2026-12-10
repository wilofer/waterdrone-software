import numpy as np
from scipy.spatial import Delaunay


def triangulate(x, y, max_edge=None):
    pts = np.column_stack([x, y])
    tris = Delaunay(pts).simplices
    if max_edge is not None:
        p0 = pts[tris[:, 0]]
        p1 = pts[tris[:, 1]]
        p2 = pts[tris[:, 2]]
        e0 = np.sum((p1 - p0) ** 2, axis=1)
        e1 = np.sum((p2 - p1) ** 2, axis=1)
        e2 = np.sum((p0 - p2) ** 2, axis=1)
        longest_sq = np.maximum(e0, np.maximum(e1, e2))
        tris = tris[longest_sq <= max_edge ** 2]
    return tris