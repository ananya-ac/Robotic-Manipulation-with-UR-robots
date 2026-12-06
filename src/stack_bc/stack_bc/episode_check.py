"""Plan a whole scripted stacking episode on a sampled cluttered layout before accepting it (collect).

In the cluttered station some layouts are infeasible for an expert in ways the layout sampler's
geometric checks (clutter.ReachChecker) can't see: a carry that must detour where the planner finds
no route, a retreat whose straight line runs into joint limits, a transit the streamed IK can't
follow. Live, each of those wastes a whole attempt; here they cost a re-sample during the reset.

EpisodeChecker.check plans, without executing, exactly the moves the oracle will make for the stack
order rule collect uses with --order nearest_marker (base = the cube nearest the marker, then the
next nearest): per cube, pick = transit to the hover -> LIN descend -> LIN test lift, place =
transit to the hover over the place pose -> LIN descend -> LIN retreat (expert_pool.segment_targets,
the expert's own speeds / hover / transit planner). It uses the live MoveItMotion (plan_* only,
with its retries and transit path checks) against the GT world set to the sampled layout, plus
teleop.StreamedMotion.untrackable on every move. The held cube rides on the tip at its grasp pose.
Returns None, or the first failing move.

This biases demos toward layouts the expert can solve - as any scripted-demo pipeline that drops
failed attempts already does, only cheaper.
"""

import numpy as np

from stack_bc import rotations as rot
from stack_bc import task
from stack_bc.expert_pool import segment_targets
from stack_bc.motion import TRANSIT_PROFILES, PlanningFailure

MAX_LAYOUT_CHECKS = 15     # samples per reset before giving up and running the last one anyway


def nearest_marker_order(cube_xy, marker_xy):
    d = np.linalg.norm(np.asarray(cube_xy) - np.asarray(marker_xy)[None, :2], axis=1)
    return [int(i) for i in np.argsort(d)]


class _Snap:
    def __init__(self, ee, cube_pos, cube_rot):
        self.ee, self.cube_pos, self.cube_rot = ee, cube_pos, cube_rot


class EpisodeChecker:
    def __init__(self, motion, teleop, world, kin, expert):
        """motion: the live MoveItMotion; teleop: the StreamedMotion (waypoints / untrackable);
        world: the GTScene's GTWorld (rebuilt from the live state by GTScene.clear after the reset);
        kin: ArmKinematics; expert: the oracle.ExpertProfile being collected - or a list of them
        (collect --check-experts): a layout must then plan end to end for EVERY one, so each
        expert's demos come from the same layout distribution (the whole-pool check)."""
        self.motion, self.teleop, self.world, self.kin = motion, teleop, world, kin
        self.experts = list(expert) if isinstance(expert, (list, tuple)) else [expert]

    def _move(self, kind, T, q, label):
        e = self.expert
        try:
            if kind == "transit":
                self.world.allow_contact(False)
                times, positions = self.motion.plan_ompl(T, q, e.transit_vel, e.transit_acc, label=label,
                                                         profile=TRANSIT_PROFILES[e.transit])
            else:
                self.world.allow_contact(True)
                speed = e.v_approach if kind == "lin_approach" else e.v_lift
                times, positions = self.motion.plan_lin(T, speed, q, label=label)
        except PlanningFailure as exc:
            raise _Fail(f"{label}: {exc}")
        finally:
            self.world.allow_contact(False)
        why = self.teleop.untrackable(q, self.teleop.waypoints(times, positions), positions[-1])
        if why is not None:
            raise _Fail(f"{label}: not trackable ({why})")
        return np.asarray(positions[-1], dtype=float)

    def check(self, cube_xy, cube_yaw, marker_xy, obstacles):
        """None if every move of the episode plans (and streams) for every expert; else the first
        failing expert and move."""
        for expert in self.experts:
            self.expert = expert
            why = self._check_one(cube_xy, cube_yaw, marker_xy, obstacles)
            if why is not None:
                return f"{expert.name} {why}" if len(self.experts) > 1 else why
        return None

    def _check_one(self, cube_xy, cube_yaw, marker_xy, obstacles):
        pos = np.column_stack([cube_xy, np.full(len(cube_xy), task.CUBE_REST_Z)]).astype(float)
        R = np.array([rot.rot_z(y) for y in cube_yaw])
        q = np.asarray(task.SCAN_Q, dtype=float)
        order = nearest_marker_order(cube_xy, marker_xy)
        try:
            for level, c in enumerate(order):
                # pick c
                self.world.set(pos, R, obstacles=obstacles)
                moves = segment_targets(_Snap(self.kin.fk_world(q), pos, R), [("pick", c)], self.expert, marker_xy)
                T_tip_held = None
                for kind, T in moves:
                    if kind == "lin_lift" and T_tip_held is None:     # grasped: the cube rides on the tip
                        ee = self.kin.fk_world(q)
                        T_tip_held = np.linalg.inv(ee) @ rot.pose_matrix(pos[c], R[c])
                        self.world.set(pos, R, c, T_tip_held, obstacles=obstacles)
                    q = self._move(kind, T, q, f"pick{level}/{kind}")
                T_cube = self.kin.fk_world(q) @ T_tip_held
                pos[c], R[c] = T_cube[:3, 3], T_cube[:3, :3]
                # place c on the marker (level 0) or on the previous cube
                dst = None if level == 0 else order[level - 1]
                self.world.set(pos, R, c, T_tip_held, obstacles=obstacles)
                moves = segment_targets(_Snap(self.kin.fk_world(q), pos, R), [("place", c, dst, level)],
                                        self.expert, marker_xy)
                for kind, T in moves:
                    if kind == "lin_lift":                            # released: the retreat leaves it
                        T_cube = self.kin.fk_world(q) @ T_tip_held
                        pos[c], R[c] = T_cube[:3, 3], T_cube[:3, :3]
                        self.world.set(pos, R, obstacles=obstacles)
                    q = self._move(kind, T, q, f"place{level}/{kind}")
        except _Fail as exc:
            return str(exc)
        return None


class _Fail(Exception):
    pass


__all__ = ["EpisodeChecker", "MAX_LAYOUT_CHECKS", "nearest_marker_order"]
