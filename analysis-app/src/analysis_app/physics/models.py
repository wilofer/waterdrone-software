from typing import Callable, NamedTuple
import numpy as np


class Model(NamedTuple):
    func: Callable        # func(glob, src, xyz) -> (n,)
    glob_names: tuple     # names of the G global parameters
    src_names: tuple      # names of the P per-source parameters; always starts "x", "y", "z"
    setup: Callable       # setup(E, v) -> (glob_spec, src_spec)


def _delta(src, xyz):
    d = xyz[:, None, :] - src[None, :, :3]
    r = np.linalg.norm(d, axis=-1)
    return d, r


def _point(glob, src, xyz):
    _, r = _delta(src, xyz)
    return glob[0] + np.sum(src[:, 3] / r, axis=1)


def _point_flow(glob, src, xyz):
    u_inf, kx, ky = glob
    d, r = _delta(src, xyz)
    k_norm = np.hypot(kx, ky)
    exponent = kx * d[:, :, 0] + ky * d[:, :, 1] - k_norm * r
    return u_inf + np.sum((src[:, 3] / r) * np.exp(exponent), axis=1)


def _setup_point(E, v):
    v_min = float(np.min(v))
    v_range = float(np.ptp(v))
    w0 = 0.05 * E * v_range
    glob_spec = [(v_min, -np.inf, np.inf, v_range)]
    src_spec = [(w0, 0.0, np.inf, w0)]
    return glob_spec, src_spec


def _setup_point_flow(E, v):
    v_min = float(np.min(v))
    v_range = float(np.ptp(v))
    w0 = 0.05 * E * v_range
    k_scale = 10.0 / E
    glob_spec = [
        (v_min, -np.inf, np.inf, v_range),
        (0.0, -10.0, 10.0, k_scale),
        (0.0, -10.0, 10.0, k_scale),
    ]
    src_spec = [(w0, 0.0, np.inf, w0)]
    return glob_spec, src_spec


MODELS = {
    "point": Model(
        func=_point,
        glob_names=("u_inf",),
        src_names=("x", "y", "z", "w"),
        setup=_setup_point,
    ),
    "point_flow": Model(
        func=_point_flow,
        glob_names=("u_inf", "kx", "ky"),
        src_names=("x", "y", "z", "w"),
        setup=_setup_point_flow,
    ),
}