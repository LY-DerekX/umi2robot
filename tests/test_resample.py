import numpy as np

from umi2robot.convert.resample import NS, make_grid, match_nearest


def test_grid_is_exact_and_does_not_drift():
    g = make_grid(0, 210 * NS, 30)
    assert len(g) == 210 * 30 + 1
    assert g[-1] == 210 * NS
    assert np.all(np.diff(g) >= NS // 30) and np.all(np.diff(g) <= NS // 30 + 1)


def test_match_nearest_flags_large_offsets_and_invalid_frames():
    grid = make_grid(0, 2 * NS, 30)
    src = np.round(np.arange(0, 2.1, 1 / 29.97) * NS).astype(np.int64)     # 相机实为 29.97 Hz
    valid = np.ones(len(src), bool)
    valid[10:15] = False
    idx, off, ok = match_nearest(grid, src, max_offset_ns=int(16.7e6), src_valid=valid)
    assert np.all(np.abs(off[ok]) <= 16.7e6)
    assert not np.any(np.isin(idx[ok], np.arange(10, 15)))
    assert (~ok).sum() > 0                                                  # 无效源帧附近的网格点被标为无效


def test_bracket_never_splices_over_a_bad_sample():
    from umi2robot.convert.resample import bracket
    t = np.arange(10, dtype=np.int64) * 33_333_333
    valid = np.ones(10, bool)
    valid[5] = False                                            # 孤立坏点
    grid = np.array([t[4] + 10_000_000, t[5], t[5] + 10_000_000, t[7]], dtype=np.int64)
    i, j, a, span, ok = bracket(t, valid, grid, max_span_ns=50_000_000)
    assert ok.tolist() == [False, False, False, True]           # 坏点两侧都不插值，恰好落在有效样本上的可以用
    assert span[3] == 0 and i[3] == j[3] == 7


def test_bracket_respects_span_limit_and_interpolates():
    from umi2robot.convert.resample import bracket, interp_linear
    t = np.array([0, 33_000_000, 133_000_000], dtype=np.int64)  # 第二个间隔 100 ms，是缺口
    v = np.ones(3, bool)
    grid = np.array([16_500_000, 80_000_000], dtype=np.int64)
    i, j, a, span, ok = bracket(t, v, grid, max_span_ns=50_000_000)
    assert ok.tolist() == [True, False]
    assert abs(interp_linear(np.array([0.0, 1.0, 2.0]), i, j, a)[0] - 0.5) < 1e-12


def test_interp_rot_midpoint():
    from scipy.spatial.transform import Rotation
    from umi2robot.convert.resample import interp_rot
    R = Rotation.from_euler("z", [[0], [90]], degrees=True).as_matrix()
    out = interp_rot(R, np.array([0]), np.array([1]), np.array([0.5]))
    assert np.allclose(out[0], Rotation.from_euler("z", 45, degrees=True).as_matrix())
