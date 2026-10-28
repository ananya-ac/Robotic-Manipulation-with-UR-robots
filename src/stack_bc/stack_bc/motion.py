"""MoveIt (moveit_py) motion for the scripted oracles: Pilz LIN for straight moves (every task move
of oracle_obj_known), OMPL for free-space moves (oracle_obj_unknown's transits).

Each move is planned as one time-parameterized trajectory and executed by JTC through MoveIt's
FollowJointTrajectory path - smooth, like the earlier mujoco_grasp_test.py setup - instead of
being streamed point-by-point. Pilz LIN gives straight Cartesian lines with trapezoidal velocity
profiles and is deterministic (unlike OMPL), so repeated demos of the same situation look the same.

The planned trajectory of the move in progress (with its sim-time start) is kept so the recorder
can log the DESIRED pose at any tick (paper Sec. 7.1: actions are setpoints, not measured states).

moveit_py setup (config builder, use_sim_time, /clock QoS overrides, gripper-server settle) is
taken from ur_control_examples/mujoco_grasp_test.py, where each piece is explained.

Homing between episodes is NOT done here (it is never recorded): EEExecutor.move_joints sends a
plain joint trajectory. A Pilz PTP to a RobotState goal segfaulted inside moveit_py's
RobotState.set_joint_group_positions binding, even with the robot model kept alive.
"""

import threading

import numpy as np
from moveit.core.kinematic_constraints import construct_link_constraint
from moveit.planning import MoveItPy, PlanRequestParameters

from stack_bc import rotations as rot
from stack_bc.kinematics import ARM_JOINTS
from stack_bc.moveit_config import moveit_py_params

ARM_GROUP = "ur_manipulator"
TIP_LINK = "gripper_tip_link"
MAX_TRANS_VEL = 1.0      # pilz_cartesian_limits.yaml max_trans_vel; LIN speed = this * scaling


class PlanningFailure(RuntimeError):
    pass


# ---- request / result helpers (shared with planner_backend.OfflinePlanner) ----------------------

def plan_params(robot, planner_id, vel_scale, acc_scale, pipeline="pilz_industrial_motion_planner"):
    p = PlanRequestParameters(robot, "plan_request_params")
    p.planning_pipeline = pipeline
    p.planner_id = planner_id
    p.max_velocity_scaling_factor = float(vel_scale)
    p.max_acceleration_scaling_factor = float(acc_scale)
    return p


def set_pose_goal(component, T_world):
    """Goal: gripper_tip_link at T_world (4x4, world), position within 1 mm and orientation EXACT
    (a loose one let OMPL reach the goal at an arbitrary wrist orientation, see
    ur_control_examples/mujoco_grasp_test.py)."""
    pos, quat = T_world[:3, 3], rot.matrix_to_quat(T_world[:3, :3])
    component.set_goal_state(motion_plan_constraints=[construct_link_constraint(
        TIP_LINK, "world", cartesian_position=list(map(float, pos)), cartesian_position_tolerance=0.001,
        orientation=list(map(float, quat)), orientation_tolerance=0.01)])


def trajectory_arrays(result):
    """(times (N,), positions (N, 6) in ARM_JOINTS order) of a successful plan result."""
    jt = result.trajectory.get_robot_trajectory_msg().joint_trajectory
    idx = [jt.joint_names.index(n) for n in ARM_JOINTS]
    times = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points])
    positions = np.array([[p.positions[i] for i in idx] for p in jt.points])
    return times, positions


class MoveItMotion:
    def __init__(self, robot_description: str, sim_now, mirror_scene: bool = False):
        """robot_description: the live URDF string. sim_now: callable -> current sim time (s).
        mirror_scene: plan against move_group's sensor-built scene (see moveit_config.py)."""
        self._sim_now = sim_now
        config = moveit_py_params(robot_description, mirror_scene=mirror_scene)
        self.robot = MoveItPy(node_name="stack_bc_moveit", config_dict=config)
        self.arm = self.robot.get_planning_component(ARM_GROUP)
        self.scene_monitor = self.robot.get_planning_scene_monitor()

        self._lock = threading.Lock()
        self._active = None   # (t0_sim, times (N,), positions (N, 6)) of the executing/last move

    # ---- planning + execution ----------------------------------------------------------------

    def _plan(self, params, label, q_start=None):
        """Plan from the measured state, or from arm joints q_start (collect --exec interp: the
        commanded configuration, see teleop.py; the scene's attached bodies are kept, as in
        planner_backend.OfflinePlanner._start_state). Returns the plan result."""
        if q_start is None:
            self.arm.set_start_state_to_current_state()
        else:
            with self.scene_monitor.read_only() as scene:
                rs = scene.current_state
            jp = rs.joint_positions
            jp.update(zip(ARM_JOINTS, map(float, q_start)))
            rs.joint_positions = jp
            rs.update()
            self.arm.set_start_state(robot_state=rs)
        result = self.arm.plan(single_plan_parameters=params)
        if not result:
            raise PlanningFailure(f"{label}: {params.planning_pipeline} {params.planner_id or 'default'} planning failed")
        return result

    def plan_lin(self, T_world, speed, q_start, acc_scale=0.3, label="lin"):
        """lin()'s plan from q_start, not executed: (times (N,), positions (N, 6))."""
        set_pose_goal(self.arm, T_world)
        return trajectory_arrays(self._plan(plan_params(self.robot, "LIN", speed / MAX_TRANS_VEL, acc_scale),
                                            label, q_start))

    def plan_ompl(self, T_world, q_start, vel_scale=0.2, acc_scale=0.3, label="ompl"):
        """ompl()'s plan from q_start, not executed: (times (N,), positions (N, 6))."""
        set_pose_goal(self.arm, T_world)
        return trajectory_arrays(self._plan(plan_params(self.robot, "", vel_scale, acc_scale, pipeline="ompl"),
                                            label, q_start))

    def _plan_and_execute(self, params, label):
        result = self._plan(params, label)
        times, positions = trajectory_arrays(result)
        with self._lock:
            self._active = (self._sim_now(), times, positions)
        status = self.robot.execute(result.trajectory, controllers=[])  # blocks until JTC reports done
        status = str(getattr(status, "status", status))  # ExecutionStatus -> "SUCCEEDED", "ABORTED", ...
        self.last_status = (label, status)
        if status != "SUCCEEDED":
            print(f"[motion] {label}: execution {status}", flush=True)

    def lin(self, T_world, speed, acc_scale=0.3, label="lin"):
        """Straight-line move of gripper_tip_link to T_world (4x4, world frame) at `speed` m/s."""
        set_pose_goal(self.arm, T_world)
        self._plan_and_execute(plan_params(self.robot, "LIN", speed / MAX_TRANS_VEL, acc_scale), label)

    def ompl(self, T_world, vel_scale=0.2, acc_scale=0.3, label="ompl"):
        """Free-space move of gripper_tip_link to T_world with OMPL (default planner, RRTConnect),
        collision-checked against the planning scene (the octomap with --scene sensors, GT boxes
        with --transit ompl). The goal orientation is exact, as for lin()."""
        set_pose_goal(self.arm, T_world)
        self._plan_and_execute(plan_params(self.robot, "", vel_scale, acc_scale, pipeline="ompl"), label)

    # ---- desired state for the recorder ------------------------------------------------------

    def desired_q(self, t_sim):
        """Planned arm configuration at sim time t_sim (linear between trajectory points; holds the
        last point after the move ends). None before the first move."""
        with self._lock:
            active = self._active
        if active is None:
            return None
        t0, times, positions = active
        tau = np.clip(t_sim - t0, times[0], times[-1])
        return np.array([np.interp(tau, times, positions[:, j]) for j in range(positions.shape[1])])

    def forget(self):
        """Drop the stored trajectory (after a reset teleports the robot)."""
        with self._lock:
            self._active = None

    def shutdown(self):
        self.robot.shutdown()
