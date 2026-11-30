"""Fit a body-fixed point whose world position is constant.

This is a diagnostic estimator, not proof of contact or a calibrated TCP.
Input rotations map the device reference frame into the recorded world frame;
translations and the returned point have the same length unit.
"""
from __future__ import annotations

import numpy as np

from .rotations import proper_rotation_mask


def fit_pivot(rotations, translations):
    """Solve R_i p + t_i = c by centered linear least squares.

    Centering eliminates c. Rank three is required to identify all components
    of p. Full numerical rank alone does not establish useful excitation.
    Residuals are 3-D distances, not per-coordinate RMS and not accuracy bounds.
    """
    rot = np.asarray(rotations, dtype=float)
    pos = np.asarray(translations, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) < 3:
        raise ValueError("At least three 3-D translations are required")
    if rot.shape != (len(pos), 3, 3):
        raise ValueError("One 3x3 rotation is required per translation")
    if not np.isfinite(pos).all() or not np.all(proper_rotation_mask(rot)):
        raise ValueError("Finite translations and proper rotations are required")
    a = (rot - rot.mean(axis=0)).reshape(-1, 3)
    b = -(pos - pos.mean(axis=0)).reshape(-1)
    point, _, rank, singular = np.linalg.lstsq(a, b, rcond=1e-10)
    if rank != 3:
        raise ValueError("Pivot position is unobservable: centered rotation rank < 3")
    world = np.einsum("nij,j->ni", rot, point) + pos
    center = world.mean(axis=0)
    errors = np.linalg.norm(world - center, axis=1)
    return {
        "point": point,
        "world_center": center,
        "residuals": errors,
        "rms_distance": float(np.sqrt(np.mean(errors ** 2))),
        "max_distance": float(errors.max()),
        "singular_values": singular,
        "singular_values_per_sqrt_sample": singular / np.sqrt(len(pos)),
        "condition_number": float(singular[0] / singular[-1]),
        "rank": int(rank),
    }
