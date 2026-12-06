"""Detour waypoints for transit planners that can't find their own way around an obstacle (STOMP).

STOMP optimizes from the straight joint-space line between start and goal with small local
perturbations: when the cluttered station's wall or a post sits between them, every perturbation
of a path through the obstacle still goes through it, and no parameter fixes that (notes/multi_expert.md 3,
STOMP sweeps). Here the detour is handed to it:

  1. plan start -> goal directly (the planner's own retries / path checks);
  2. if that fails: take the first obstacle the top-view start -> goal segment crosses (footprint
     inflated by the carried cube / fingers + planning padding), put a waypoint beside it - left or
     right of a post, past either end of the wall - at the transit's carry height, shorter detour
     first (a fixed rule: the same layout always gets the same detour);
  3. plan start -> waypoint and waypoint -> goal (each may detour once more: at most 2 waypoints),
     join, and re-time the joined path as ONE move (smoothstep in arc length: no stop at the waypoint).

The obstacle poses are the GT world's (scene_gt.GTWorld.obstacles, set before every plan).
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from stack_bc import clutter
from stack_bc import rotations as rot
from stack_bc import task

# Footprint inflation for "the transit line crosses this obstacle" and for waypoint clearance: the
# carried cube's half diagonal (2.8 cm) + closed fingers / camera sweep + the planning padding.
SWEEP_HALF = 0.045
MAX_DEPTH = 2              # waypoints per transit
TABLE_MARGIN = 0.03


class DetourFailure(RuntimeError):
    pass


def _inflate():
    return SWEEP_HALF + clutter.PLAN_PADDING


def _pose2d(name, pose):
    """(x, y, yaw) of an obstacle given as a sampled (x, y, yaw) or a measured 4x4."""
    if np.shape(pose) == (4, 4):
        return float(pose[0, 3]), float(pose[1, 3]), float(rot.yaw_of(np.asarray(pose)[:3, :3]))
    return tuple(float(v) for v in pose)


def _active(obstacles):
    return {n: _pose2d(n, p) for n, p in (obstacles or {}).items()
            if p is not None and not clutter.is_parked(_pose2d(n, p)[:2])}


def first_blocker(pts, obstacles):
    """(name, pose2d, t) of the first obstacle whose inflated footprint the top-view tip path pts
    (N, 2) enters; t = fraction along the path."""
    ts = np.linspace(0.0, 1.0, len(pts))
    best = None
    for name, pose in obstacles.items():
        hit = np.flatnonzero(clutter.footprint_dist(pts, name, pose) < _inflate())
        if len(hit) and (best is None or ts[hit[0]] < best[2]):
            best = (name, pose, ts[hit[0]])
    return best


def candidate_waypoints(p0, p1, name, pose, obstacles):
    """Top-view waypoints around one obstacle, shorter detour first, each clear of every obstacle
    (inflated) and on the table."""
    x, y, yaw = pose
    c = np.array([x, y])
    gap = _inflate() + 0.01
    if name == clutter.WALL:
        u = np.array([np.cos(yaw), np.sin(yaw)])
        cands = [c + s * u * (clutter.WALL_HALF[0] + gap) for s in (1.0, -1.0)]
    else:
        d = p1 - p0
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        cands = [c + s * n * (clutter.POST_RADIUS + gap) for s in (1.0, -1.0)]
    lo = task.TABLE_CENTER_XY - task.TABLE_HALF_EXTENT + TABLE_MARGIN
    hi = task.TABLE_CENTER_XY + task.TABLE_HALF_EXTENT - TABLE_MARGIN
    ok = [w for w in cands if np.all(w >= lo) and np.all(w <= hi)
          and all(clutter.footprint_dist(w, n_, p_)[0] >= _inflate() for n_, p_ in obstacles.items())]
    return sorted(ok, key=lambda w: np.linalg.norm(w - p0) + np.linalg.norm(p1 - w))


def waypoint_pose(T0, T1, xy):
    """Tip pose at xy: carry height = the higher end, top-down orientation halfway between the ends."""
    R = Slerp([0.0, 1.0], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))([0.5]).as_matrix()[0]
    return rot.pose_matrix([xy[0], xy[1], max(T0[2, 3], T1[2, 3])], R)


def retime(legs):
    """Join [(times, positions)] into one move: the summed duration, spread along joint-space arc
    length with a smoothstep profile (rest at both ends, no stop in between)."""
    q = np.concatenate([np.asarray(legs[0][1])] + [np.asarray(p)[1:] for _, p in legs[1:]])
    duration = float(sum(np.asarray(t)[-1] for t, _ in legs))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    u = s / max(s[-1], 1e-9)
    x = np.linspace(0.0, 1.0, 2001)
    h = 3 * x ** 2 - 2 * x ** 3                         # smoothstep: fraction of the path done at time x
    return np.interp(u, h, x) * duration, q


def plan_with_detours(plan_leg, kin, q_start, T_goal, obstacles, depth=0):
    """plan_leg(q0, T) -> (times, positions), raising on failure (the planner's own retries / checks).
    Direct first; then via waypoints (module docstring). Raises the last failure if none works."""
    try:
        return plan_leg(q_start, T_goal)
    except Exception as exc:          # noqa: BLE001 - PlanningFailure or the caller's equivalent
        last = exc
    active = _active(obstacles)
    if depth >= MAX_DEPTH or not active:
        raise last
    T0 = kin.fk_world(q_start)
    p0, p1 = T0[:2, 3], T_goal[:2, 3]
    # Test the path the planner STARTS from (STOMP: the straight joint-space line, an arc around the
    # base in top view), not the straight top-view segment: the arc passes posts beside the segment.
    q_goal = kin.ik_world_branch(T_goal, q_start, task.SCAN_Q)
    if q_goal is not None:
        qs = np.linspace(np.asarray(q_start, float), q_goal, 40)
        pts = np.array([kin.fk_world(q)[:2, 3] for q in qs])
    else:
        pts = np.linspace(p0, p1, 40)
    blocker = first_blocker(pts, active)
    if blocker is None:
        raise last
    for xy in candidate_waypoints(p0, p1, blocker[0], blocker[1], active):
        T_w = waypoint_pose(T0, T_goal, xy)
        try:
            leg1 = plan_with_detours(plan_leg, kin, q_start, T_w, obstacles, depth + 1)
            leg2 = plan_with_detours(plan_leg, kin, np.asarray(leg1[1][-1], float), T_goal, obstacles, depth + 1)
        except Exception as exc:      # noqa: BLE001
            last = exc
            continue
        return retime([leg1, leg2])
    raise last


__all__ = ["plan_with_detours", "first_blocker", "candidate_waypoints", "retime", "DetourFailure"]
