import copy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_so101 import CFG, ARM5
from umi2robot.robot.so101 import SO101, GripperMap
from umi2robot.robot.execution import plan_action, execute_plan
from umi2robot.geometry.rotations import rot6d_to_rotmat, rotmat_to_rot6d


def limits():
    return dict(min_dt_s=.01,max_dt_s=1.0,max_joint_velocity=30,
                max_position_error_m=1e-4,max_orientation_error_rad=1e-3,max_gripper_speed_mps=.1)


def target(robot,q,width=.02):
    T=robot.fk(q,width)
    return np.r_[T[:3,3],rotmat_to_rot6d(T[:3,:3]),width]


def test_full_tcp_axes_and_width_offset():
    cfg=copy.deepcopy(CFG)
    cfg['tcp_transform']={'translation_m':[.03,0,0],'rotation_xyzw':Rotation.from_euler('z',90,degrees=True).as_quat().tolist(),
                          'width_coefficient':[0,.5,0],'reference_width_m':0}
    robot=SO101(cfg,ARM5)
    with pytest.raises(ValueError,match='Width-dependent'):
        robot.fk(np.zeros(5))
    T=robot.fk(np.zeros(5),.04)
    base=SO101(CFG,ARM5).fk(np.zeros(5))
    assert np.allclose(T[:3,3]-base[:3,3],[0,.02,0])
    assert np.allclose(T[:3,:3],Rotation.from_euler('z',90,degrees=True).as_matrix())
    result=robot.ik(T,np.ones(5),width_m=.04)
    assert result.ok
    assert np.allclose(robot.fk(result.q,.04),T,atol=1e-3)


def test_rotation_decoder_rejects_zero_collinear_and_nonfinite():
    for x in (np.zeros(6),[1,0,0,2,0,0],[1,0,0,np.nan,1,0]):
        with pytest.raises(ValueError): rot6d_to_rotmat(x)
    with pytest.raises(ValueError,match='finite'):
        GripperMap(0,np.nan,0,.08)
    with pytest.raises(ValueError,match='Joint units'):
        SO101({**CFG,'joint_units':'normalized_100'},ARM5)


def test_execution_needs_bounds_and_explicit_send_and_rejects_stale():
    robot=SO101(CFG,ARM5); q=np.zeros(5); goal=target(robot,q)
    held=plan_action(robot,q,.02,goal,.1)
    assert not held.accepted and held.reasons[0].startswith('missing_limit')
    p=plan_action(robot,q,.02,goal,.1,limits=limits())
    assert p.accepted
    class Transport:
        def __init__(self): self.sent=[]
        def send_action(self,x): self.sent.append(x); return x
    t=Transport()
    assert execute_plan(p,t)['status']=='dry_run' and not t.sent
    assert execute_plan(p,t,execute=True)['executed'] and len(t.sent)==1
    p.created_monotonic_s-=2
    assert execute_plan(p,t,execute=True)['failure_type']=='stale_plan'
    assert len(t.sent)==1


def test_workspace_bounds_apply_to_the_commanded_tcp_not_only_the_target():
    # IK stops within its residual tolerance, so a target inside the box does not keep the
    # commanded TCP inside; the workspace check used to look at the target alone.
    robot=SO101(CFG,ARM5); q=np.full(5,3.9)
    T=robot.fk(np.full(5,4.),.02)
    T[:3,:3]=T[:3,:3]@Rotation.from_rotvec([0,0,2e-4]).as_matrix()        # a yaw the 5-DoF wrist cannot follow
    goal=np.r_[T[:3,3],rotmat_to_rot6d(T[:3,:3]),.02]
    bounds={**limits(),'max_position_error_m':5e-4,'max_orientation_error_rad':5e-3}
    free=plan_action(robot,q,.02,goal,.1,limits=bounds)
    assert free.accepted and free.pos_err_m>0
    reached=robot.fk(np.asarray(free.q_command),.02)[:3,3]
    box=np.stack([goal[:3]-1,goal[:3]+1])
    for axis in range(3):                                   # the target sits on the face the command overshoots
        box[1 if reached[axis]>goal[axis] else 0,axis]=goal[axis]
    p=plan_action(robot,q,.02,goal,.1,limits={**bounds,'workspace_m':box.tolist()})
    assert not p.accepted and 'workspace_limit' in p.reasons
    assert np.allclose(p.checks['commanded_tcp_m'],reached)


def test_bad_targets_time_speed_and_missing_acceleration_history_rejected():
    robot=SO101(CFG,ARM5); q=np.zeros(5); goal=target(robot,q)
    assert 'control_period_out_of_range' in plan_action(robot,q,.02,goal,5,limits=limits()).reasons
    invalid=goal.copy(); invalid[3:9]=0
    assert 'degenerate_rotation' in plan_action(robot,q,.02,invalid,.1,limits=limits()).reasons
    invalid=goal.copy(); invalid[-1]=.2
    assert 'gripper_target_out_of_calibration' in plan_action(robot,q,.02,invalid,.1,limits=limits()).reasons
    p=plan_action(robot,q,.02,target(robot,np.ones(5)*5),.1,limits={**limits(),'max_joint_velocity':.001})
    assert not p.accepted and 'joint_velocity_limit' in p.reasons
    p=plan_action(robot,q,.02,goal,.1,limits={**limits(),'max_joint_acceleration':30})
    assert not p.accepted and 'missing_previous_velocity' in p.reasons
