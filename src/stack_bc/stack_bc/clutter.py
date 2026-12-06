"""Obstacle layouts for the cluttered station world (worlds/dp_station_clutter_mujoco.xml).

One low wall and one or two tall posts stand on the table between the cubes, so a transit has
several distinct routes (over / around the wall, left / right of a post) and the choice of motion
planner matters (notes/multi_expert.md). Geometry mirrors the MJCF - keep them in sync.

  sample_clutter(rng, cube_xy, marker_xy)  -> {name: (x, y, yaw) or None (parked)}
  sample_clutter_layout(rng, reach=None)   -> cube_xy, cube_yaw, marker_xy, obstacle poses
  apply_clutter_qpos(model, qpos, poses)   writes the obstacle free joints into a qpos
  ReachChecker(scene_dir).ok(...)          the arm's vertical grasp / place paths at every cube and
                                           at the marker (stack levels 0-2) don't touch an obstacle

Rules (sample_clutter):
  * clearance: every obstacle's footprint is >= CLEARANCE from every cube and the marker centre,
    so the gripper's hover -> grasp column (fingers open, any of the 4 face-aligned yaws) is free;
  * the wall crosses the straight segment from one cube to the marker (it matters for that carry);
  * each post sits near a cube -> marker or cube -> cube segment (within POST_OFFSET of the line),
    so a straight transit is blocked or tight;
  * posts stay out of the arm's corridor (the wedge from each target back toward the robot base),
    where the forearm / wrist would hit them on the vertical grasp or place;
  * obstacles stay on the table (EDGE_MARGIN inside its edge); they may stand outside the spawn
    region; obstacles keep OBSTACLE_GAP between each other.
"""

import numpy as np

from stack_bc import rotations as rot
from stack_bc import task

WALL = "obst_wall"
POSTS = ("obst_post_0", "obst_post_1")
OBSTACLES = (WALL, *POSTS)
WALL_HALF = np.array([0.09, 0.008, 0.08])        # box half-extents (x along the wall): 16 cm tall
POST_HALF = 0.015                 # square posts, 3 x 3 cm (cylinders toppled at reset, see the world file)
POST_RADIUS = POST_HALF * np.sqrt(2)   # bounding circle of a post's footprint
POST_HALF_HEIGHT = {"obst_post_0": 0.10, "obst_post_1": 0.105}   # 20 / 21 cm: tops under the reset sweep (world file)
PARK = {WALL: (-2.0, -2.0, 0.08), "obst_post_0": (-2.0, -2.3, 0.10), "obst_post_1": (-2.0, -2.6, 0.105)}

CLEARANCE = 0.08        # obstacle surface to a cube / marker centre: open fingers (85 mm) + the
                        # gripper body; 0.065 let the knuckles touch the wall in ~6 % of layouts
OBSTACLE_GAP = 0.02     # between obstacle surfaces
EDGE_MARGIN = 0.02      # inside the table edge
MIN_SEGMENT = 2 * CLEARANCE + 2 * WALL_HALF[1] + 0.01   # a segment the wall can cross with clearance
POST_OFFSET = 0.04      # max distance of a post centre from the segment it blocks
P_TWO_POSTS = 0.5
# Planning clearance (live smoke 2026-11-19: unpadded plans grazed the obstacles once streamed with
# noise / tracking lag, and MoveIt's gripper meshes are larger than MuJoCo's). The expert plans
# against obstacles inflated by PLAN_PADDING (scene_gt.obstacle_objects); ReachChecker rejects
# layouts whose vertical grasp / place paths come within REACH_MARGIN of an obstacle in MuJoCo.
PLAN_PADDING = 0.025   # 1.5 cm still let a fingertip brush a post once executed (live smoke, late 2026-11-19)
REACH_MARGIN = PLAN_PADDING + 0.01
# DAgger recovery (notes/multi_expert.md 5, first clutter DAgger run): the policy leaves cubes / the tip closer
# to obstacles than the layout check allows, and then the full padding rejects the expert's short vertical
# moves. DESCENT_PADDING: the slow vertical descents onto a cube / the stack and the lifts / retreats after
# them (dagger --descent-padding). ESCAPE_PADDING: the straight back-off lift planned from a start state
# that is already inside the full padding. Transits keep PLAN_PADDING.
DESCENT_PADDING = 0.01
ESCAPE_PADDING = 0.005
# The arm reaches every target from the robot base (world origin): its forearm and wrist sweep the
# wedge from the target back toward the base, above the table. A post (taller than any transit)
# in that wedge is hit by the arm on the vertical grasp / place (ReachChecker: ~65 % of layouts
# rejected, mostly forearm / wrist_1 vs a post). Posts stay out of it. Measured over 300 cube
# layouts: CLEARANCE 0.08 + 55 deg -> 2 % rejected by the arm check (65 % without the corridor).
ARM_CORRIDOR_DEG = 55.0
ARM_CORRIDOR_LEN = 0.35


def half_height(name):
    return WALL_HALF[2] if name == WALL else POST_HALF_HEIGHT[name]


CAMERA_LINK = "camera_link"
# camera_link's URDF collision box (realsense d435 macro): size 0.02505 x 0.09 x 0.025 at xyz (0, -0.0175, 0);
# 3 x 5 x 3 sample points over it (spacing <= 2.25 cm, under REACH_MARGIN)
CAMERA_BOX_POINTS = np.array([[x, y - 0.0175, z] for x in (-0.0125, 0.0, 0.0125)
                              for y in np.linspace(-0.045, 0.045, 5) for z in (-0.0125, 0.0, 0.0125)])


def half_extents(name):
    """(3,) box half-extents of an obstacle."""
    return WALL_HALF.copy() if name == WALL else np.array([POST_HALF, POST_HALF, POST_HALF_HEIGHT[name]])


def obstacle_boxes(obstacles):
    """[(4x4 world pose of the box centre, half-extents (3,))] for the obstacles on the table, from either
    env.Snapshot.obstacles ({name: 4x4 or None}) or layout poses ({name: (x, y, yaw) or None}); parked /
    missing obstacles are skipped. The format policy_server.py's clearance guidance takes (reset "guide")."""
    boxes = []
    for name, pose in (obstacles or {}).items():
        if pose is None:
            continue
        pose = np.asarray(pose, dtype=float)
        if pose.shape == (4, 4):
            if is_parked(pose[:3, 3]):
                continue
            T = pose
        else:
            x, y, yaw = pose
            T = np.eye(4)
            T[:3, :3] = rot.rot_z(yaw)
            T[:3, 3] = [x, y, task.TABLE_TOP_Z + half_height(name)]
        boxes.append((T.copy(), half_extents(name)))
    return boxes


def is_parked(pos):
    """Whether an obstacle position is in the off-table parking area (PARK, x = -2)."""
    return float(pos[0]) < -1.5


DISTURB_POS = 0.01             # m an obstacle may move during a demo before it counts as hit
DISTURB_TILT = np.radians(5.0)


def disturbance(before, after):
    """(max displacement m, max tilt change rad) between two env.Snapshot.obstacles dicts."""
    dp, dt = 0.0, 0.0
    for name, T0 in (before or {}).items():
        T1 = (after or {}).get(name)
        if (T0 is None) != (T1 is None):
            return np.inf, np.inf
        if T0 is None:
            continue
        dp = max(dp, float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])))
        dt = max(dt, float(np.arccos(np.clip(T0[:3, 2] @ T1[:3, 2], -1.0, 1.0))))
    return dp, dt


def disturbed(before, after):
    dp, dt = disturbance(before, after)
    return dp > DISTURB_POS or dt > DISTURB_TILT


def poses_from_qpos(model, qpos):
    """{obstacle: (x, y, yaw) or None = parked} from a clutter-world qpos (a recorded first tick)."""
    out = {}
    for name in OBSTACLES:
        adr = _free_adr(model, name)
        w, x, y, z = qpos[adr + 3:adr + 7]
        out[name] = None if is_parked(qpos[adr:adr + 3]) else (
            float(qpos[adr]), float(qpos[adr + 1]), float(rot.yaw_of(rot.quat_to_matrix([x, y, z, w]))))
    return out


def _wall_dist(p, x, y, yaw):
    """Distance from points p (N, 2) to the wall's footprint rectangle (0 inside)."""
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.atleast_2d(p) - [x, y]
    local = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])
    q = np.maximum(np.abs(local) - WALL_HALF[:2], 0.0)
    return np.linalg.norm(q, axis=1)


def _post_dist(p, x, y, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.atleast_2d(p) - [x, y]
    local = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])
    return np.linalg.norm(np.maximum(np.abs(local) - POST_HALF, 0.0), axis=1)


def footprint_dist(p, name, pose):
    x, y, yaw = pose
    return _wall_dist(p, x, y, yaw) if name == WALL else _post_dist(p, x, y, yaw)


def _footprint_points(name, pose, n=16):
    """Boundary samples of a footprint (for obstacle-obstacle gaps and the table check)."""
    x, y, yaw = pose
    if name == WALL:
        hx, hy = WALL_HALF[:2]
        corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy], [hx, hy]])
        pts = np.concatenate([np.linspace(corners[i], corners[i + 1], n // 4, endpoint=False) for i in range(4)])
        c, s = np.cos(yaw), np.sin(yaw)
        return pts @ np.array([[c, s], [-s, c]]) + [x, y]
    h = POST_HALF
    corners = np.array([[h, h], [-h, h], [-h, -h], [h, -h], [h, h]])
    pts = np.concatenate([np.linspace(corners[i], corners[i + 1], n // 4, endpoint=False) for i in range(4)])
    c, s = np.cos(yaw), np.sin(yaw)
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def _on_table(name, pose):
    pts = _footprint_points(name, pose)
    lo = task.TABLE_CENTER_XY - task.TABLE_HALF_EXTENT + EDGE_MARGIN
    hi = task.TABLE_CENTER_XY + task.TABLE_HALF_EXTENT - EDGE_MARGIN
    return bool(np.all((pts >= lo) & (pts <= hi)))


def _segments_cross(a, b, c, d):
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return orient(a, b, c) != orient(a, b, d) and orient(c, d, a) != orient(c, d, b)


def wall_crosses(pose, a, b):
    """Whether the wall's centre line crosses segment a-b."""
    x, y, yaw = pose
    u = np.array([np.cos(yaw), np.sin(yaw)]) * WALL_HALF[0]
    return _segments_cross(np.array([x, y]) - u, np.array([x, y]) + u, a, b)


def in_arm_corridor(p, targets):
    """Whether point p lies in the wedge from any target toward the robot base (see ARM_CORRIDOR_*)."""
    for t in np.atleast_2d(targets):
        v, to_base = np.asarray(p) - t, -t
        dist = np.linalg.norm(v)
        if dist < 1e-9:
            return True
        cos = np.dot(v, to_base) / (dist * np.linalg.norm(to_base))
        if dist < ARM_CORRIDOR_LEN and cos > np.cos(np.deg2rad(ARM_CORRIDOR_DEG)):
            return True
    return False


def in_keepout(p, keepout):
    """Whether a post centred at p is in ReachChecker.keepout (the grid cell or a neighbour is blocked)."""
    if keepout is None:
        return False
    b = keepout["blocked"]
    i = int(round((p[0] - keepout["x0"]) / keepout["res"]))
    j = int(round((p[1] - keepout["y0"]) / keepout["res"]))
    return bool(b[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].any()) if 0 <= i < b.shape[0] and 0 <= j < b.shape[1] else False


def _valid(name, pose, targets, placed, keepout=None):
    if not _on_table(name, pose) or np.any(footprint_dist(targets, name, pose) < CLEARANCE):
        return False
    if name in POSTS and (in_arm_corridor(pose[:2], targets) or in_keepout(pose[:2], keepout)):
        return False
    pts = _footprint_points(name, pose)
    return all(np.all(footprint_dist(pts, other, op) >= OBSTACLE_GAP) for other, op in placed.items())


def sample_clutter(rng, cube_xy, marker_xy, max_tries=200, keepout=None):
    """Obstacle poses for one cube / marker layout, or None if the rules can't be met. keepout:
    ReachChecker.keepout (the arm's reset sweep), avoided by the posts."""
    cube_xy, marker_xy = np.asarray(cube_xy, float), np.asarray(marker_xy, float)
    targets = np.vstack([cube_xy, marker_xy])
    to_marker = [(c, marker_xy) for c in cube_xy if np.linalg.norm(c - marker_xy) >= MIN_SEGMENT]
    if not to_marker:
        return None
    segments = [(a, b) for a, b in to_marker]
    segments += [(cube_xy[i], cube_xy[j]) for i in range(len(cube_xy)) for j in range(i + 1, len(cube_xy))
                 if np.linalg.norm(cube_xy[i] - cube_xy[j]) >= MIN_SEGMENT]
    n_posts = 2 if rng.random() < P_TWO_POSTS else 1
    for _ in range(max_tries):
        placed = {}
        # wall: across a cube -> marker segment, roughly perpendicular to it
        a, b = to_marker[rng.integers(len(to_marker))]
        t = rng.uniform(0.35, 0.65)
        d = b - a
        yaw = np.arctan2(d[1], d[0]) + np.pi / 2 + rng.uniform(-np.pi / 6, np.pi / 6)
        centre = a + t * d + rng.uniform(-0.04, 0.04) * np.array([np.cos(yaw), np.sin(yaw)])
        wall = (centre[0], centre[1], (yaw + np.pi) % (2 * np.pi) - np.pi)
        if not (_valid(WALL, wall, targets, placed) and wall_crosses(wall, a, b)):
            continue
        placed[WALL] = wall
        ok = True
        for name in POSTS[:n_posts]:
            for _ in range(50):
                a, b = segments[rng.integers(len(segments))]
                d = b - a
                n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                p = a + rng.uniform(0.3, 0.7) * d + rng.uniform(-POST_OFFSET, POST_OFFSET) * n
                if _valid(name, (p[0], p[1], 0.0), targets, placed, keepout):
                    placed[name] = (p[0], p[1], 0.0)
                    break
            else:
                ok = False
                break
        if ok:
            return {name: placed.get(name) for name in OBSTACLES}
    return None


def sample_clutter_layout(rng, reach=None, max_tries=10000):   # 2.5 cm padding: ~400 tries (~25 s) typical; 2000 was hit in collection
    """Cubes + marker (StackEnv.sample_layout, the existing task distribution) and obstacles.
    reach: an optional ReachChecker; layouts whose grasp / place paths touch an obstacle are
    resampled. Returns (cube_xy, cube_yaw, marker_xy, poses, n_rejected)."""
    from stack_bc.env import StackEnv   # lazy: env pulls in rclpy
    rejected = 0
    for _ in range(max_tries):
        cube_xy, cube_yaw, marker_xy = StackEnv.sample_layout(rng, marker=True)
        poses = sample_clutter(rng, cube_xy, marker_xy, keepout=None if reach is None else reach.keepout)
        if poses is not None and (reach is None or reach.ok(cube_xy, cube_yaw, marker_xy, poses)):
            return cube_xy, cube_yaw, marker_xy, poses, rejected
        rejected += 1
    raise RuntimeError("could not sample a cluttered layout")


def _free_adr(model, name):
    return model.jnt_qposadr[model.body(name).jntadr[0]]


def apply_clutter_qpos(model, qpos, poses):
    """Write obstacle poses (None = parked) into a qpos of the clutter world, resting on the table."""
    for name in OBSTACLES:
        pose = poses.get(name) if poses else None
        if pose is None:
            pos, yaw = PARK[name], 0.0
        else:
            pos, yaw = (pose[0], pose[1], task.TABLE_TOP_Z + half_height(name)), pose[2]
        qx, qy, qz, qw = rot.matrix_to_quat(rot.rot_z(yaw))
        adr = _free_adr(model, name)
        qpos[adr:adr + 7] = [*pos, qw, qx, qy, qz]


def set_cubes_qpos(model, qpos, cube_xy, cube_yaw, marker_xy=None):
    """Cubes resting on the table (and the marker), as reset_world places them."""
    for name, (x, y), yaw in zip(task.CUBE_NAMES, cube_xy, cube_yaw):
        qx, qy, qz, qw = rot.matrix_to_quat(rot.rot_z(yaw))
        adr = _free_adr(model, name)
        qpos[adr:adr + 7] = [x, y, task.CUBE_REST_Z, qw, qx, qy, qz]
    if marker_xy is not None:
        adr = _free_adr(model, task.MARKER_NAME)
        qpos[adr:adr + 7] = [marker_xy[0], marker_xy[1], task.MARKER_Z, 1, 0, 0, 0]


class ReachChecker:
    """Arm-vs-obstacle contact along the vertical grasp / place paths (feasibility.vertical_path):
    hover -> target at each cube (level 0) and at the marker for stack levels 0-2, every face-aligned
    grasp yaw that has an IK path. Cubes are parked away (only obstacles count)."""

    def __init__(self, scene_dir=None, model=None, urdf=None):
        """From an offline scene build (scene_dir), or a loaded clutter-world MjModel + its URDF
        string (the live StackEnv's)."""
        import os
        import mujoco
        from stack_bc.feasibility import vertical_path
        from stack_bc.kinematics import ArmKinematics
        self._mj, self._path = mujoco, vertical_path
        if scene_dir is not None:
            urdf = open(os.path.join(scene_dir, "robot_only.urdf")).read()
            model = mujoco.MjModel.from_xml_path(os.path.join(scene_dir, "scene.xml"))
        import copy
        self.kin = ArmKinematics(urdf)
        # The wrist camera has no collision geom in MuJoCo but a box in the URDF (MoveIt rejected
        # descents for camera_link contacts, live smoke 2026-11-19): checked from its URDF pose.
        self.cam_kin = ArmKinematics(urdf, tip_link=CAMERA_LINK)
        self.m = copy.deepcopy(model)      # own copy: contact margins are raised below
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        for i, name in enumerate(task.CUBE_NAMES):
            adr = _free_adr(self.m, name)
            self.d.qpos[adr:adr + 7] = [5.0 + i, 5.0, 0.1, 1, 0, 0, 0]
        # every body in the arm's kinematic subtree: links, gripper AND the wrist camera mount (live smoke
        # 2026-11-19: MoveIt rejected descents for camera_link contacts the link list had missed)
        root = self.m.body("shoulder_link").id

        def in_arm(i):
            while i > 0:
                if i == root:
                    return True
                i = int(self.m.body_parentid[i])
            return False
        self.robot_bodies = {i for i in range(self.m.nbody) if in_arm(i)}
        self.obstacle_geoms = {g for g in range(self.m.ngeom)
                               if self.m.body(self.m.geom_bodyid[g]).name in OBSTACLES}
        for g in self.obstacle_geoms:      # report robot contacts within REACH_MARGIN, not just penetration
            self.m.geom_margin[g] = REACH_MARGIN
        self.keepout = self._reset_sweep_keepout()

    def _reset_sweep_keepout(self, res=0.02, n_sweep=11):
        """Grid {x0, y0, res, blocked (nx, ny)} over the table of post centres the posts must avoid:
        the tallest post placed there comes within REACH_MARGIN (mj_geomDistance) of a robot geom at
        some point of the HOME_Q -> SCAN_Q reset move. The open gripper hangs at z ~0.45 over the
        spawn region there, below the 0.60 / 0.65 m post tops."""
        mj, m, d = self._mj, self.m, self.d
        tall = max(POSTS, key=lambda n: POST_HALF_HEIGHT[n])
        adr = _free_adr(m, tall)
        post_geom = next(g for g in self.obstacle_geoms if m.body(m.geom_bodyid[g]).name == tall)
        robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.robot_bodies]
        lo = task.TABLE_CENTER_XY - task.TABLE_HALF_EXTENT
        xs = np.arange(lo[0], lo[0] + 2 * task.TABLE_HALF_EXTENT + 1e-9, res)
        ys = np.arange(lo[1], lo[1] + 2 * task.TABLE_HALF_EXTENT + 1e-9, res)
        blocked = np.zeros((len(xs), len(ys)), dtype=bool)
        saved = d.qpos[adr:adr + 7].copy()
        fromto = np.zeros(6)
        for s in np.linspace(0.0, 1.0, n_sweep):
            d.qpos[:6] = (1 - s) * np.asarray(task.HOME_Q) + s * np.asarray(task.SCAN_Q)
            d.qpos[6:12] = 0.0
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    if blocked[i, j]:
                        continue
                    d.qpos[adr:adr + 7] = [x, y, task.TABLE_TOP_Z + POST_HALF_HEIGHT[tall], 1, 0, 0, 0]
                    mj.mj_kinematics(m, d)
                    for g in robot_geoms:
                        if mj.mj_geomDistance(m, d, g, post_geom, REACH_MARGIN, fromto) < REACH_MARGIN:
                            blocked[i, j] = True
                            break
        d.qpos[adr:adr + 7] = saved
        return {"x0": float(xs[0]), "y0": float(ys[0]), "res": res, "blocked": blocked}

    def _camera_touches(self, q_arm, poses):
        """Whether the URDF camera_link collision box comes within REACH_MARGIN of an obstacle box."""
        T = self.cam_kin.fk_world(q_arm)
        pts = CAMERA_BOX_POINTS @ T[:3, :3].T + T[:3, 3]
        for name, pose in (poses or {}).items():
            if pose is None:
                continue
            x, y, yaw = pose
            half = WALL_HALF if name == WALL else np.array([POST_HALF, POST_HALF, POST_HALF_HEIGHT[name]])
            c, s = np.cos(yaw), np.sin(yaw)
            d = pts - [x, y, task.TABLE_TOP_Z + half[2]]
            local = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
            if np.min(np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1)) < REACH_MARGIN:
                return True
        return False

    def _touches(self, q_arm, poses=None):
        if poses is not None and self._camera_touches(q_arm, poses):
            return True
        self.d.qpos[:6] = q_arm
        self.d.qpos[6:12] = 0.0
        self._mj.mj_forward(self.m, self.d)
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if c.dist < REACH_MARGIN and ((b1 in self.robot_bodies and c.geom2 in self.obstacle_geoms) or
                               (b2 in self.robot_bodies and c.geom1 in self.obstacle_geoms)):
                return True
        return False

    def ok(self, cube_xy, cube_yaw, marker_xy, poses):
        apply_clutter_qpos(self.m, self.d.qpos, poses)
        # Every episode resets with the arm at HOME_Q, then moves (joint-linear) to SCAN_Q: an obstacle
        # there is ejected at reset (live smoke 2026-11-19: posts toppled before the episode began).
        for s in np.linspace(0.0, 1.0, 21):
            if self._touches((1 - s) * np.asarray(task.HOME_Q) + s * np.asarray(task.SCAN_Q), poses):
                return False
        checks = [(xy, [yaw], task.CUBE_REST_Z) for xy, yaw in zip(cube_xy, cube_yaw)]
        checks += [(marker_xy, list(cube_yaw), task.CUBE_REST_Z + level * task.CUBE_SIZE) for level in (0, 1, 2)]
        for xy, yaws, z in checks:
            for yaw in yaws:
                for k in range(4):
                    path = self._path(self.kin, xy, yaw + k * np.pi / 2, z, task.HOME_Q)
                    if path is not None and any(self._touches(q, poses) for q in path):
                        return False
        return True
