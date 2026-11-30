import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from umi2robot.geometry.pivot import fit_pivot


def test_exact_multiaxis_pivot_and_world_frame_invariance():
    rng = np.random.default_rng(517)
    rot = Rotation.random(60, random_state=rng).as_matrix()
    point = np.array([0.11, 0.003, -0.045])
    center = np.array([0.7, -0.2, 1.1])
    pos = center - np.einsum("nij,j->ni", rot, point)
    result = fit_pivot(rot, pos)
    np.testing.assert_allclose(result["point"], point, atol=1e-12)
    np.testing.assert_allclose(result["world_center"], center, atol=1e-12)
    assert result["rms_distance"] < 1e-12
    q = Rotation.from_euler("xyz", [0.5, -0.3, 0.1]).as_matrix()
    moved = fit_pivot(q @ rot, pos @ q.T + [1, 2, 3])
    np.testing.assert_allclose(moved["point"], point, atol=1e-12)


def test_single_axis_and_stationary_rotations_are_unobservable():
    for rot in (Rotation.from_euler("z", np.linspace(-0.5, 0.5, 40)[:, None]).as_matrix(),
                np.repeat(np.eye(3)[None], 40, axis=0)):
        pos = [1, 2, 3] - np.einsum("nij,j->ni", rot, [0.1, 0.02, -0.04])
        with pytest.raises(ValueError, match="unobservable"):
            fit_pivot(rot, pos)


def test_moving_contact_has_nonzero_residual():
    rng = np.random.default_rng(831)
    rot = Rotation.random(100, random_state=rng).as_matrix()
    pos = -np.einsum("nij,j->ni", rot, [0.1, 0, -0.04])
    pos[:, 0] += np.linspace(0, 0.1, len(pos))
    assert fit_pivot(rot, pos)["rms_distance"] > 0.02


def test_bad_rotation_is_not_silently_projected():
    rot = np.repeat(np.eye(3)[None], 4, axis=0)
    rot[0, 0, 0] = 2
    with pytest.raises(ValueError, match="proper rotations"):
        fit_pivot(rot, np.zeros((4, 3)))
