import numpy as np
from scipy.optimize import least_squares


def fit_n_sources(model, xyz, v, n_sources, n_starts=5, seed=0, max_nfev=100):
    G = len(model.glob_names)
    P = len(model.src_names)

    x_min, y_min = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    x_max, y_max = float(xyz[:, 0].max()), float(xyz[:, 1].max())
    E = float(max(x_max - x_min, y_max - y_min))
    z0 = 0.05 * E

    glob_spec, src_spec = model.setup(E, v)

    lb = [s[1] for s in glob_spec]
    ub = [s[2] for s in glob_spec]
    scales = [s[3] for s in glob_spec]
    glob_start = [s[0] for s in glob_spec]
    src_tail_start = [s[0] for s in src_spec]

    for _ in range(n_sources):
        lb.extend([x_min, y_min, 0.0] + [s[1] for s in src_spec])
        ub.extend([x_max, y_max, E] + [s[2] for s in src_spec])
        scales.extend([E / 20.0, E / 20.0, z0] + [s[3] for s in src_spec])

    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    scales = np.asarray(scales, dtype=float)

    def residual(p):
        return model.func(p[:G], p[G:].reshape(n_sources, P), xyz) - v

    rng = np.random.default_rng(seed)
    n_pts = len(v)
    best_res = None

    for _ in range(n_starts):
        idx = rng.choice(n_pts, size=n_sources, replace=n_pts < n_sources)
        p0 = list(glob_start)
        for k in idx:
            p0.extend([float(xyz[k, 0]), float(xyz[k, 1]), z0] + src_tail_start)
        p0 = np.clip(np.asarray(p0, dtype=float), lb, ub)

        res = least_squares(
            residual,
            p0,
            bounds=(lb, ub),
            x_scale=scales,
            max_nfev=max_nfev,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    glob = best_res.x[:G].copy()
    src = best_res.x[G:].reshape(n_sources, P).copy()
    src = src[np.argsort(src[:, 3])]
    S = float(np.sum(best_res.fun ** 2))
    return glob, src, S


def fit_sources(model, xyz, v, n_max=6, n_starts=5, seed=0, gain=0.5, max_points=3000):
    step = max(1, len(v) // max_points)
    xyz_fit = xyz[::step]
    v_fit = v[::step]

    tol = 1e-8 * float(np.sum((v_fit - np.mean(v_fit)) ** 2))

    S_list = []
    best_glob = None
    best_src = None

    for n in range(1, n_max + 1):
        glob, src, S = fit_n_sources(
            model, xyz_fit, v_fit, n_sources=n, n_starts=n_starts, seed=seed
        )
        if n >= 2 and S > gain * S_list[-1]:
            break
        S_list.append(S)
        best_glob, best_src = glob, src
        if S <= tol:
            break

    return best_glob, best_src, S_list