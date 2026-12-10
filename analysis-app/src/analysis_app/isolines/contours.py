from collections import defaultdict
import numpy as np
from scipy.interpolate import splprep, splev


def _chain(segments, points):
    adj = defaultdict(list)
    for a, b in segments:
        adj[a].append(b)
        adj[b].append(a)

    visited = set()
    polylines = []

    def walk(start, closed):
        chain = [start]
        visited.add(start)
        curr = start
        while True:
            nxt = None
            for nb in adj[curr]:
                if nb not in visited:
                    nxt = nb
                    break
            if nxt is None:
                break
            visited.add(nxt)
            chain.append(nxt)
            curr = nxt
        if closed:
            chain.append(start)
        polylines.append(np.array([points[k] for k in chain], dtype=float))

    for node in list(adj):
        if len(adj[node]) == 1 and node not in visited:
            walk(node, closed=False)

    for node in list(adj):
        if node not in visited:
            walk(node, closed=True)

    return polylines


def isolines(x, y, v, tris, levels):
    result = {}
    for level in levels:
        L = float(level)
        above = v >= L
        marks = above[tris]
        s = marks.sum(axis=1)
        ctris = tris[(s == 1) | (s == 2)]

        if len(ctris) == 0:
            result[L] = []
            continue

        c0 = above[ctris[:, 0]] != above[ctris[:, 1]]
        c1 = above[ctris[:, 1]] != above[ctris[:, 2]]
        c2 = above[ctris[:, 2]] != above[ctris[:, 0]]

        edges = np.stack([ctris[:, [0, 1]], ctris[:, [1, 2]], ctris[:, [2, 0]]], axis=1)
        mask = np.stack([c0, c1, c2], axis=1)
        crossed_edges = edges[mask].reshape(-1, 2, 2)
        sorted_edges = np.sort(crossed_edges, axis=-1)

        uniq_edges, inv = np.unique(sorted_edges.reshape(-1, 2), axis=0, return_inverse=True)
        u = uniq_edges[:, 0]
        w = uniq_edges[:, 1]
        t = (L - v[u]) / (v[w] - v[u])
        pts_xy = np.column_stack([x[u] + t * (x[w] - x[u]), y[u] + t * (y[w] - y[u])])

        segments = inv.reshape(-1, 2).tolist()
        result[L] = _chain(segments, pts_xy)

    return result


def smooth_line(line, smooth_m=5.0, n_per_point=3, tol=0.01):
    closed = bool(np.allclose(line[0], line[-1]))
    pts = line[:-1] if closed else line

    kept = [pts[0]]
    for pt in pts[1:]:
        if np.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1]) >= tol:
            kept.append(pt)
    if closed:
        while len(kept) > 1 and np.hypot(kept[-1][0] - kept[0][0], kept[-1][1] - kept[0][1]) < tol:
            kept.pop()
        kept.append(kept[0])

    p = np.asarray(kept, dtype=float)
    if len(p) < 4:
        return line

    tck, _ = splprep([p[:, 0], p[:, 1]], s=len(p) * (smooth_m ** 2), per=closed)
    u_new = np.linspace(0.0, 1.0, n_per_point * len(p))
    sx, sy = splev(u_new, tck)
    return np.column_stack([sx, sy])