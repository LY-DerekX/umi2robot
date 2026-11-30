import numpy as np
import pytest

from test_so101 import ARM5, CFG
from umi2robot.robot.bimanual import load_base_calibration, save_base_calibration
from umi2robot.robot.quality_constraints import environment_checks, width_check
from umi2robot.robot.so101 import SO101


def test_aperture_compares_requests_before_the_command_conversion_clips_them():
    arm = SO101(CFG, ARM5)
    check = width_check(arm, [0.04, 0.09, -0.005])
    assert check["status"] == "fail"
    assert check["first_violation_frame"] == 1 and check["violation_frames"] == 2
    assert check["max_above_m"] == pytest.approx(0.01)
    assert check["max_below_m"] == pytest.approx(0.005)
    assert width_check(arm, [0.0, 0.08])["status"] == "pass"
    with pytest.raises(ValueError, match="finite"):
        width_check(arm, [float("nan")])


def test_sampled_fingertip_penetration_even_with_tcp_above_plane():
    cfg = {**CFG, "gripper": {**CFG["gripper"], "geometry": {"fixed_tip_centre_tip_m": [0, 0, -.03]}}}
    arms = {"right": SO101(cfg, ARM5)}
    # At zero configuration tcp.z = 0.10 m and fixed fingertip.z = 0.07 m.
    path = {"right": np.zeros((2, 5))}
    widths = {"right": [.03, .03]}
    result = environment_checks(arms, path, widths, valid={"right": [False, True]},
                                table_planes={"right": {"normal": [0., 0., 1.], "offset_m": .08}})
    check = result["table"]["right"]
    assert check["min_distance_m"] == pytest.approx(-.01)
    assert check["status"] == "fail" and check["first_violation_frame"] == 1
    assert check["frames_unchecked"] == 1
    assert check["points_in_scope"] == ["tcp", "fixed_fingertip_centre"]
    assert result["inter_arm"]["status"] == "not_applicable"


def test_inter_arm_measured_transform_and_partial_coverage(tmp_path):
    arms = {h: SO101(CFG, ARM5) for h in ["left", "right"]}
    paths = {h: np.zeros((2, 5)) for h in arms}
    widths = {h: [.04, .04] for h in arms}
    placement = tmp_path / "session.json"
    ref = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .2, 0.], [0., 0., .2]])
    save_base_calibration(placement, reference="left", other="right", points_reference=ref,
                          points_other=ref - [0., .2, 0.], measured_at="setup-1")
    cal = load_base_calibration(placement, list(arms), max_rms_m=.001)

    def check(margin, **kw):
        return environment_checks(arms, paths, widths, clearance_m=margin, base_calibration=cal, **kw)["inter_arm"]

    clear = check(.1)
    assert clear["status"] == "pass" and clear["min_distance_m"] == pytest.approx(.2)
    assert clear["base_calibration_sha256"] == cal["sha256"]
    assert check(.21)["first_violation_frame"] == 0
    widths["left"][1] = .09  # beyond the .08 m limit: computed q cannot certify the target
    partial = check(.1)
    assert partial["status"] == "pending"
    assert partial["frames_checked"] == partial["frames_unchecked"] == 1
    assert partial["first_violation_frame"] is None
    missing = environment_checks(arms, paths, widths)
    assert missing["inter_arm"]["status"] == "pending"
    assert missing["table"]["left"]["frames_checked"] == 0
