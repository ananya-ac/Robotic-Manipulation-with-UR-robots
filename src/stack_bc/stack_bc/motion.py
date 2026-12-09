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

import copy
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from moveit.core.kinematic_constraints import construct_link_constraint
from moveit.planning import MoveItPy, PlanRequestParameters

from stack_bc import rotations as rot
from stack_bc import task
from stack_bc.kinematics import ARM_JOINTS, ArmKinematics
from stack_bc.moveit_config import moveit_py_params

ARM_GROUP = "ur_manipulator"
TIP_LINK = "gripper_tip_link"
MAX_TRANS_VEL = 1.0      # pilz_cartesian_limits.yaml max_trans_vel; LIN speed = this * scaling
# Transit path checks (cluttered station, 2026-11-19): a valid OMPL / STOMP joint path that swings the
# hand high or passes the elbow / wrist singularity left the arm in configurations the streamed IK
# lost ("IK branch jump" at z 1.1 m) or the next Pilz LIN couldn't leave (elbow decel limit).
TRANSIT_MAX_Z = 0.75     # m, tip height cap along a transit (SCAN_Q's camera sits at ~0.74)


def transit_path_problem(kin, positions):
    """None if a transit's joint path keeps the tip below TRANSIT_MAX_Z and never flips the elbow
    (sign of sin q3) or the wrist (sign of sin q5); else the reason."""
    q = np.asarray(positions, dtype=float)
    for j, name in ((2, "elbow"), (4, "wrist")):
        s = np.sign(np.sin(q[:, j]))
        if np.any(s[1:] * s[:-1] < 0):
            return f"{name} flips along the path"
    z = max(kin.fk_world(qi)[2, 3] for qi in q)
    return None if z <= TRANSIT_MAX_Z else f"tip rises to z {z:.2f} > {TRANSIT_MAX_Z}"


class PlanningFailure(RuntimeError):
    pass


# ---- free-space transit experts (notes/multi_expert.md) -----------------------------------------

@dataclass(frozen=True)
class TransitProfile:
    """How one expert plans its free-space transits. Everything else (LIN descents / lifts,
    pick / place geometry, gripper timing) is shared by all experts.
    planning_time: s per request, None = moveit_cpp.yaml's plan_request_params (5 s cap; RRTConnect
    returns at its first solution). joint_goal: plan to the exact-IK joint configuration nearest the
    start (kinematics.ArmKinematics.ik_world) instead of a tip-pose constraint - STOMP takes joint
    goals only.
    retries: extra plans after a failed one (randomized planners; a failure is often a path
    MoveIt's ValidateSolution rejects at its finer resolution, and a re-plan finds another)."""
    name: str
    pipeline: str = "ompl"
    planner_id: str = ""
    planning_time: Optional[float] = None
    joint_goal: bool = False
    retries: int = 0
    # Cluttered station: on failure, re-plan via waypoints beside the blocking obstacle (detour.py),
    # using the GT world's obstacle poses (MoveItMotion.detour_world / OfflinePlanner.world).
    detour: bool = False


TRANSIT_PROFILES = {
    # the v2 demos' and DAgger iteration 1's planner: exactly the request made before profiles existed
    "rrtconnect": TransitProfile("rrtconnect"),
    # asymptotically optimal, path-length objective (ompl_planning.yaml RRTstarPathLength); refines
    # for the whole budget. AIT* was the first choice but MoveIt 2.12 doesn't register it.
    "rrtstar": TransitProfile("rrtstar", planner_id="RRTstarPathLength", planning_time=0.5),
    # stochastic trajectory optimization (stomp_planning.yaml)
    "stomp": TransitProfile("stomp", pipeline="stomp", joint_goal=True, retries=3, detour=True),
    # clutter-scene candidates (data/eval/test_clutter_planners.py, notes/multi_expert.md 3):
    # gradient trajectory optimization (chomp_planning.yaml), joint goals like STOMP
    "chomp": TransitProfile("chomp", pipeline="chomp", joint_goal=True, retries=3),
    # RRT* with a longer budget (0.5 s fails ~half the cluttered sub-goals)
    "rrtstar_2s": TransitProfile("rrtstar_2s", planner_id="RRTstarPathLength", planning_time=2.0),
    # cost-aware bidirectional RRT (keeps clearance); returns at its first solution. The second
    # cluttered-station expert (nominal_bitrrt) after STOMP failed live (it checks collisions only at
    # its 60 timesteps, so executed paths grazed the obstacles): joint goal like lazyprmstar.
    "bitrrt": TransitProfile("bitrrt", planner_id="BiTRRT", joint_goal=True, retries=3),
    # lazy roadmap, asymptotically optimal; refines for the whole budget. The cluttered-station
    # expert (nominal_lazyprmstar): joint goal (a pose goal let OMPL end on another IK branch than
    # the streamed execution follows: "IK branch jump", live smoke 2026-11-19) and 0.1 s, because
    # moveit_py planning blocks the 10 Hz recorder (1 s = 250 ms of sim at sim_speed_factor 0.25).
    # Offline (padded obstacles): 78/98 sub-goals vs 82/98 at 1 s pose goal; 0.05 s solves 3/98.
    "lazyprmstar": TransitProfile("lazyprmstar", planner_id="LazyPRMstar", planning_time=0.1, joint_goal=True,
                                  retries=3),
    # projection-based exploration; fast, raw paths jerky (MoveIt's simplifier shortens them)
    "bkpiece": TransitProfile("bkpiece", planner_id="BKPIECE"),
    # parallel planners + shortcutting / hybridization; anytime, runs the whole budget
    "aps": TransitProfile("aps", planner_id="AnytimePathShortening", planning_time=1.0),
}
DEFAULT_TRANSIT = TRANSIT_PROFILES["rrtconnect"]


# ---- request / result helpers (shared with planner_backend.OfflinePlanner) ----------------------

def plan_params(robot, planner_id, vel_scale, acc_scale, pipeline="pilz_industrial_motion_planner",
                planning_time=None):
    p = PlanRequestParameters(robot, "plan_request_params")
    p.planning_pipeline = pipeline
    p.planner_id = planner_id
    p.max_velocity_scaling_factor = float(vel_scale)
    p.max_acceleration_scaling_factor = float(acc_scale)
    if planning_time is not None:
        p.planning_time = float(planning_time)
    return p


def transit_params(robot, profile, vel_scale, acc_scale):
    return plan_params(robot, profile.planner_id, vel_scale, acc_scale, pipeline=profile.pipeline,
                       planning_time=profile.planning_time)


def arm_state(scene_monitor, q):
    """A RobotState copied from the planning scene (so it keeps the scene's attached bodies - the
    held cube) with the arm joints set to q. Never edits the scene's live state: current_state is
    rewritten by the monitor thread, and editing it after the lock is released segfaulted."""
    with scene_monitor.read_only() as scene:
        rs = copy.copy(scene.current_state)
    jp = rs.joint_positions
    jp.update(zip(ARM_JOINTS, map(float, q)))
    rs.joint_positions = jp
    rs.update()
    return rs


def set_transit_goal(component, scene_monitor, kin, T_world, q_seed, profile):
    """The goal of a transit to T_world: a tip-pose constraint (set_pose_goal), or, with
    profile.joint_goal, the exact-IK configuration nearest q_seed. Raises PlanningFailure if
    that pose has no IK solution."""
    if not profile.joint_goal:
        set_pose_goal(component, T_world)
        return
    q_goal = kin.ik_world_branch(T_world, q_seed, task.SCAN_Q)   # SCAN_Q's arm configuration
    if q_goal is None:
        raise PlanningFailure(f"{profile.name}: no IK solution for the transit goal")
    component.set_goal_state(robot_state=arm_state(scene_monitor, q_goal))


def warm_up_stomp(plan_transit, kin):
    """One throwaway STOMP plan with NOTHING attached, made before anything can be attached.

    MoveIt's STOMP (Jazzy, moveit_planners/stomp/include/stomp_moveit/cost_functions.hpp,
    getCollisionCostFunction) checks collisions with a function-local `static` RobotState copied from the
    scene on the first STOMP plan of the process and never refreshed: only the arm joints are updated
    later. If that first plan has the held cube attached, every later STOMP plan carries a phantom cube
    at the tip (picks near cubes time out); if not, STOMP never sees a held cube and carries are checked
    only by the ValidateSolution adapter. The demos (clutter_200_stomp) were collected in the second
    regime (an episode starts with a pick), so this pins every process to it. plan_transit(q0, T) plans
    one STOMP transit; failures are ignored (the static is set by the first cost evaluation)."""
    q0 = np.asarray(task.SCAN_Q, dtype=float)
    T = kin.fk_world(q0).copy()
    T[2, 3] -= 0.03
    try:
        plan_transit(q0, T)
    except Exception:       # noqa: BLE001 - only the side effect matters
        pass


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
        self._urdf = robot_description
        self._kin = None
        self.detour_world = None   # scene_gt.GTWorld whose obstacles detour profiles route around (collect / dagger)
        config = moveit_py_params(robot_description, mirror_scene=mirror_scene)
        self.robot = MoveItPy(node_name="stack_bc_moveit", config_dict=config)
        self.arm = self.robot.get_planning_component(ARM_GROUP)
        self.scene_monitor = self.robot.get_planning_scene_monitor()

        self._lock = threading.Lock()
        self._active = None   # (t0_sim, times (N,), positions (N, 6)) of the executing/last move
        # before any attach (warm_up_stomp: MoveIt STOMP's static collision RobotState)
        warm_up_stomp(lambda q, T: self.plan_ompl(T, q, label="stomp_warm_up", profile=TRANSIT_PROFILES["stomp"]),
                      self.kin)

    # ---- planning + execution ----------------------------------------------------------------

    def _plan(self, params, label, q_start=None):
        """Plan from the measured state, or from arm joints q_start (collect --exec interp: the
        commanded configuration, see teleop.py; the scene's attached bodies are kept, as in
        planner_backend.OfflinePlanner._start_state). Returns the plan result."""
        if q_start is None:
            self.arm.set_start_state_to_current_state()
        else:
            self.arm.set_start_state(robot_state=arm_state(self.scene_monitor, q_start))
        result = self.arm.plan(single_plan_parameters=params)
        if not result:
            raise PlanningFailure(f"{label}: {params.planning_pipeline} {params.planner_id or 'default'} planning failed")
        return result

    def plan_lin(self, T_world, speed, q_start, acc_scale=0.3, label="lin"):
        """lin()'s plan from q_start, not executed: (times (N,), positions (N, 6))."""
        set_pose_goal(self.arm, T_world)
        return trajectory_arrays(self._plan(plan_params(self.robot, "LIN", speed / MAX_TRANS_VEL, acc_scale),
                                            label, q_start))

    @property
    def kin(self):
        """Exact IK for joint-goal transit profiles (built on first use)."""
        if self._kin is None:
            self._kin = ArmKinematics(self._urdf)
        return self._kin

    def _measured_q(self):
        with self.scene_monitor.read_only() as scene:
            jp = scene.current_state.joint_positions
        return np.array([jp[n] for n in ARM_JOINTS], dtype=float)

    def plan_ompl(self, T_world, q_start, vel_scale=0.2, acc_scale=0.3, label="ompl", profile=None):
        """ompl()'s plan from q_start, not executed: (times (N,), positions (N, 6)). profile: the
        transit expert (TRANSIT_PROFILES; default rrtconnect)."""
        profile = profile or DEFAULT_TRANSIT

        def leg(q0, T):
            for attempt in range(profile.retries + 1):
                try:
                    set_transit_goal(self.arm, self.scene_monitor, self._kin_if(profile), T, q0, profile)
                    times, positions = trajectory_arrays(self._plan(transit_params(self.robot, profile, vel_scale,
                                                                                   acc_scale), label, q0))
                    why = transit_path_problem(self.kin, positions)
                    if why is not None:
                        raise PlanningFailure(f"{label}: {why}")
                    return times, positions
                except PlanningFailure:
                    if attempt == profile.retries:
                        raise
        obstacles = getattr(self.detour_world, "obstacles", None)
        if profile.detour and obstacles:
            from stack_bc.detour import plan_with_detours
            return plan_with_detours(leg, self.kin, np.asarray(q_start, float), T_world, obstacles)
        return leg(q_start, T_world)

    def _kin_if(self, profile):
        return self.kin if profile.joint_goal else None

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

    def ompl(self, T_world, vel_scale=0.2, acc_scale=0.3, label="ompl", profile=None):
        """Free-space move of gripper_tip_link to T_world with the transit expert `profile`
        (default rrtconnect: OMPL's default planner, RRTConnect), collision-checked against the
        planning scene (the octomap with --scene sensors, GT boxes with --transit ompl). The goal
        orientation is exact, as for lin()."""
        profile = profile or DEFAULT_TRANSIT
        q_seed = self._measured_q() if profile.joint_goal else None
        set_transit_goal(self.arm, self.scene_monitor, self._kin_if(profile), T_world, q_seed, profile)
        self._plan_and_execute(transit_params(self.robot, profile, vel_scale, acc_scale), label)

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
