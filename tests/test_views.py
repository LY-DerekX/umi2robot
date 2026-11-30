import numpy as np

from umi2robot.geometry.rotations import quat_xyzw_to_rotmat
from scipy.spatial.transform import Rotation

from umi2robot.training.views import apply_relative, make_state_action, relative_targets


def test_action_is_future_state_and_tail_is_dropped():
    n = 10
    pos = np.c_[np.arange(n), np.zeros(n), np.zeros(n)].astype(float)
    R = quat_xyzw_to_rotmat(np.tile([0, 0, 0, 1.0], (n, 1)))
    state, action, keep = make_state_action(pos, R, np.linspace(0, 0.1, n), offset_frames=2)
    assert len(state) == len(action) == n - 2
    assert np.allclose(action[:, 0], state[:, 0] + 2)      # 两帧之后的位置
    assert keep.tolist() == list(range(n - 2))


# v0.3：相对位姿处理器。RealOmni 的世界系和 SO-101 的基座系不同，换成相对当前 TCP 的位姿后结果与坐标系无关
def test_relative_targets_are_frame_invariant_and_invertible():
    rng = np.random.default_rng(0)
    n = 30
    pos, R, w = rng.normal(size=(n, 3)), Rotation.random(n, random_state=1).as_matrix(), rng.uniform(0, 0.1, n)
    rel, mask = relative_targets(pos, R, w, [1, 10])
    G, t = Rotation.random(random_state=2).as_matrix(), np.array([3.0, -1.0, 2.0])
    rel2, _ = relative_targets(pos @ G.T + t, G @ R, w, [1, 10])
    assert np.allclose(rel[mask[:, 0], 0], rel2[mask[:, 0], 0]) and np.allclose(rel[mask[:, 1], 1], rel2[mask[:, 1], 1])
    assert not mask[-10:, 1].any() and mask[:-10, 1].all()
    p, Rr, ww = apply_relative(pos[:-10], R[:-10], rel[:-10, 1])
    assert np.allclose(p, pos[10:]) and np.allclose(Rr, R[10:]) and np.allclose(ww, w[10:])


def test_relative_translation_is_expressed_in_the_current_tcp_frame():
    pos = np.array([[0.0, 0, 0], [0, 1.0, 0]])                     # 世界系里沿 +y 走 1 m
    R = np.stack([Rotation.from_euler("z", 90, degrees=True).as_matrix()] * 2)   # TCP 的 x 轴指向世界 +y
    rel, _ = relative_targets(pos, R, np.zeros(2), [1])
    assert np.allclose(rel[0, 0, :3], [1.0, 0, 0])                 # 在 TCP 系里是沿 +x 走 1 m
