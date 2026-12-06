"""Offline MoveIt planning from arbitrary joint states - no sim, no robot (the DAgger expert).

The same planners and request helpers as the live oracle (motion.py): Pilz LIN for straight
moves, OMPL (default planner, RRTConnect) for free-space transits, against the ground-truth world
of scene_gt.GTWorld. Plans are returned, never executed.

Start states: taken from the planning scene's current state with the arm joints overwritten. That
state carries the scene's attached bodies (the held cube), which a fresh RobotState would not, so
carry plans are checked with the cube in the hand. (Setting arm joints through the
`joint_positions` dict setter; RobotState.set_joint_group_positions segfaulted in this moveit_py,
see motion.py.)

Verified offline (Step 0 of the DAgger plan): MoveItPy starts without a sim given
moveit_config.moveit_py_params(offline=True), plans start exactly at the requested state, OMPL
median ~30 ms, LIN ~1 ms.
"""

from dataclasses import dataclass

import numpy as np
import rclpy
from moveit.planning import MoveItPy

from stack_bc.kinematics import ArmKinematics
from stack_bc.moveit_config import moveit_py_params
from stack_bc.motion import (ARM_GROUP, DEFAULT_TRANSIT, MAX_TRANS_VEL, arm_state, plan_params, set_pose_goal,
                             transit_path_problem,
                             PlanningFailure, set_transit_goal, trajectory_arrays, transit_params,
                             TRANSIT_PROFILES, warm_up_stomp)
from stack_bc.scene_gt import GTWorld


@dataclass
class Plan:
    times: np.ndarray       # (N,) s from the plan's start
    q: np.ndarray           # (N, 6) ARM_JOINTS order

    @property
    def duration(self):
        return float(self.times[-1])

    def q_at(self, t):
        """Joint configuration at plan time t (linear between points, clamped to the ends) -
        the same interpolation as motion.MoveItMotion.desired_q, which labeled the demos."""
        tau = np.clip(t, self.times[0], self.times[-1])
        return np.array([np.interp(tau, self.times, self.q[:, j]) for j in range(self.q.shape[1])])


class OfflinePlanner:
    def __init__(self, urdf, node_name="stack_bc_offline_planner"):
        if not rclpy.ok():
            rclpy.init()
        self.robot = MoveItPy(node_name=node_name, config_dict=moveit_py_params(urdf, offline=True))
        self.arm = self.robot.get_planning_component(ARM_GROUP)
        self.psm = self.robot.get_planning_scene_monitor()
        self.world = GTWorld(self.psm, urdf)
        self._urdf = urdf
        self._kin = ArmKinematics(urdf)
        # before any attach (motion.warm_up_stomp: MoveIt STOMP's static collision RobotState)
        warm_up_stomp(lambda q, T: self.ompl(q, T, 0.2, profile=TRANSIT_PROFILES["stomp"]), self._kin)

    def _start_state(self, q0):
        return arm_state(self.psm, q0)   # own copy, never edits the scene's live state

    def colliding(self, q0):
        """Whether the arm at q0 (with the held cube, if any) collides with the current world."""
        rs = self._start_state(q0)
        with self.psm.read_only() as scene:
            return bool(scene.is_state_colliding(robot_state=rs, joint_model_group_name=ARM_GROUP, verbose=False))

    def _plan(self, q0, T_goal, params, set_goal=None):
        self.arm.set_start_state(robot_state=self._start_state(q0))
        if set_goal is None:
            set_pose_goal(self.arm, T_goal)
        else:
            set_goal()
        result = self.arm.plan(single_plan_parameters=params)
        if not result:
            return None
        return Plan(*trajectory_arrays(result))

    def lin(self, q0, T_goal, speed, acc_scale=0.3):
        """Pilz LIN from q0 to T_goal at `speed` m/s (motion.MoveItMotion.lin's request), or None."""
        return self._plan(q0, T_goal, plan_params(self.robot, "LIN", speed / MAX_TRANS_VEL, acc_scale))

    def ompl(self, q0, T_goal, vel_scale, acc_scale=0.3, profile=None):
        """Transit from q0 to T_goal with the expert `profile` (motion.TRANSIT_PROFILES, default
        rrtconnect: motion.MoveItMotion.ompl's request), or None (also when a joint-goal profile
        finds no IK). Random: repeated calls give different paths."""
        profile = profile or DEFAULT_TRANSIT
        if profile.joint_goal and self._kin is None:
            self._kin = ArmKinematics(self._urdf)

        def goal():
            set_transit_goal(self.arm, self.psm, self._kin, T_goal, q0, profile)
        if self._kin is None:
            self._kin = ArmKinematics(self._urdf)
        def leg(q_a, T):
            def goal_():
                set_transit_goal(self.arm, self.psm, self._kin, T, q_a, profile)
            for _ in range(profile.retries + 1):   # randomized planners: re-plan after a failure (motion.plan_ompl)
                try:
                    plan = self._plan(q_a, T, transit_params(self.robot, profile, vel_scale, acc_scale), goal_)
                except PlanningFailure:
                    plan = None
                if plan is not None and transit_path_problem(self._kin, plan.q) is None:
                    return plan.times, plan.q
            raise PlanningFailure("transit: no plan")
        try:
            if profile.detour and self.world.obstacles:
                from stack_bc.detour import plan_with_detours
                return Plan(*plan_with_detours(leg, self._kin, np.asarray(q0, float), T_goal, self.world.obstacles))
            return Plan(*leg(q0, T_goal))
        except PlanningFailure:
            return None
