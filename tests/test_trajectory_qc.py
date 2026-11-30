"""Offline retargeting checks against the existing independent URDF forward model."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from umi2robot.configuration import config_path
from umi2robot.geometry.frames import make_T
from umi2robot.geometry.rotations import rotmat_to_rot6d
from umi2robot.robot.so101 import load_robot
from umi2robot.robot.trajectory_qc import screen_hand


@pytest.fixture
def robot():
    return load_robot(config_path("robots/so101.yaml"))


def observation(T, width):
    return np.r_[T[:3, 3], rotmat_to_rot6d(T[:3, :3]), width]


def test_local_reference_and_moving_midpoint_recover_a_reachable_fk_sequence(robot):
    readings = np.array([[4., -25., 32., -10., 28.], [5., -23., 34., -11., 32.],
                         [7., -20., 35., -12., 35.], [9., -19., 34., -13., 38.]])
    widths = np.array([.03, .05, .03, .03])
    world = make_T(Rotation.from_euler('xyz', [1.1, -.4, .7]).as_matrix(), [3., -2., 5.])
    T = [robot.fk(q, w) for q, w in zip(readings, widths)]
    states = [observation(world @ pose, w) for pose, w in zip(T, widths)]
    check = screen_hand(robot, states[0], states[1:], [.1, .2, .3], start_q=readings[0], initial_time_s=0)
    assert not check.failed.any()
    assert np.allclose(check.target_T, T[1:])
    assert np.max(check.position_error_m) < 1e-4
    assert np.max(check.orientation_error_rad) < 1e-4
    for q, w, reached in zip(check.q, widths[1:], check.achieved_T):
        np.testing.assert_allclose(robot.fk(q, w), reached, atol=1e-12)
    assert {k:v['frames'] for k,v in check.summary['events'].items()} == {'closing':1,'opening':1,'steady':1}
    assert check.summary['checks']['joint_velocity']['evaluated_frames'] == 0


def test_initial_transition_limit_and_reported_event_include_last_target(robot):
    q0 = [5., -33., 35., 21., 14.]
    state = observation(robot.fk(q0, .03), .03)
    pos = state.copy()
    pos[:3] += [2., 0., 0.]
    pos[-1] = .01
    check = screen_hand(robot, state, [state, pos], [.1, .2], start_q=q0, initial_time_s=0,
                        max_joint_step=.1, max_joint_velocity=1.)
    assert check.summary['checks']['position_residual']['first_frame'] == 1
    assert check.summary['checks']['joint_step']['first_frame'] == 1
    assert check.summary['checks']['joint_velocity']['first_frame'] == 1
    assert check.summary['events']['closing']['first_failed_frame'] == 1
    assert check.summary['max_position_error_m'] > 1.
    assert check.summary['checks']['joint_bounds']['failures'] == 0


def test_opening_out_of_calibration_is_reported_without_clipping_or_bridging_speed(robot):
    q0 = np.zeros(5)
    state = observation(robot.fk(q0, .05), .05)
    invalid = state.copy()
    invalid[-1] = robot.gripper.width_open_m + .03
    check = screen_hand(robot, state, [state, invalid, state, state], [.1,.2,.3,.4],
                        start_q=q0, initial_time_s=0, max_joint_velocity=10.)
    assert check.failed.tolist() == [False,True,False,False]
    assert check.width_m[1] == invalid[-1]
    assert np.isnan(check.q[1]).all()
    assert check.summary['checks']['joint_velocity']['evaluated_frames'] == 2
    assert check.summary['checks']['target_width']['first_frame'] == 1
    bad_anchor = screen_hand(robot, invalid, [state], [.1], start_q=q0, initial_time_s=0)
    assert bad_anchor.failed.tolist() == [True]
    assert bad_anchor.summary['max_position_error_m'] is None
    assert not bad_anchor.summary['initial_width_valid']
    assert not bad_anchor.ik_evaluated.any()


def test_input_errors_cannot_become_an_ik_pass(robot):
    q0 = np.zeros(5)
    valid = observation(robot.fk(q0, .05), .05)
    invalid = valid.copy()
    invalid[3:9] *= 2
    for row, q, t in [(invalid,q0,.1), (valid,[360]*5,.1), (valid,q0,0.)]:
        with pytest.raises(ValueError):
            screen_hand(robot, valid, [row], [t], start_q=q, initial_time_s=0)
