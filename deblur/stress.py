"""Stress-test conditions.

Each condition is a dict with the blur shape, target extent (pixels),
noise std, and a group name:

  sweep   : Gaussian and motion blur from tiny to beyond the training range
            (extent > 81) at a fixed in-distribution noise level.
            -> main experiment: quality vs (blur extent / receptive field)
  noise   : a few blur sizes with noise from none to 5x the training maximum
  shape   : disk (out-of-focus) blur, a shape never seen in training

Motion angles are drawn per image from a fixed seed, so a condition is fully
reproducible from (condition, image index).
"""
import numpy as np

from .data import param_for_extent
from .psf import make_psf

SWEEP_EXTENTS = [3, 5, 9, 13, 17, 25, 33, 41, 49, 57, 65, 81, 97, 113]
IN_DIST_NOISE = 0.005
NOISE_EXTENTS = [9, 25, 49]
NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05]
SHAPE_EXTENTS = [5, 9, 17, 25, 33, 49, 65, 81]


def build_conditions():
    conds = []
    for shape in ["gaussian", "motion"]:
        for e in SWEEP_EXTENTS:
            conds.append({"group": "sweep", "shape": shape, "extent": e, "noise": IN_DIST_NOISE})
    for shape in ["gaussian", "motion"]:
        for e in NOISE_EXTENTS:
            for s in NOISE_LEVELS:
                conds.append({"group": "noise", "shape": shape, "extent": e, "noise": s})
    for e in SHAPE_EXTENTS:
        conds.append({"group": "shape", "shape": "disk", "extent": e, "noise": IN_DIST_NOISE})
    for i, c in enumerate(conds):
        c["id"] = i
        c["in_train_range"] = c["shape"] != "disk" and c["extent"] <= 81 and c["noise"] <= 0.01
    return conds


_param_cache = {}


def condition_kernel(cond, image_index, seed=0):
    """The exact PSF used for `cond` on test image number `image_index`."""
    angle = 0.0
    if cond["shape"] == "motion":
        angle = float(np.random.default_rng((seed, cond["id"], image_index)).uniform(0, 180))
    key = (cond["shape"], cond["extent"], angle)
    if key not in _param_cache:
        _param_cache[key] = param_for_extent(*key)
    return make_psf(cond["shape"], _param_cache[key], angle)
