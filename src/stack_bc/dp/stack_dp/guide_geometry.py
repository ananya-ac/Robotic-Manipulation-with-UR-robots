"""Gripper / tool geometry for clearance guidance (stack_dp.guidance), in the gripper_tip_link frame.

numpy only: imported by the policy server's guidance (robodiff env, through torch tensors built from
these arrays) and by the ROS-side tests (ROS venv, no torch). Keep it free of torch / ROS imports.

The tool is approximated by axis-aligned boxes in the TIP frame (the pose the actions command: tip
position + rotation, stack_dp.relative). Tip frame: z points out of the gripper (down at a grasp),
x is the finger-closing axis, the gripper body lies at negative z. Extents measured from the MuJoCo
clutter scene's collision geoms (scene_dp_station_clutter, 2026-11-22: every gripper / wrist_3 geom's
vertices in the tip frame, fingers open) and the URDF camera_link box; data/eval/test_guidance.py
re-checks that the boxes cover the MuJoCo geoms at recorded states.

  fixed boxes   wrist (wrist_3 + coupling + gripper base, a rounded cylinder -> its bounding box),
                camera mount (wrist_3's box geom), knuckles (outer + inner knuckles at full open:
                conservative when closed), camera (URDF camera_link collision box)
  finger boxes  one per finger, moving with the width on the linkage (in along x, down along z when
                closing; see FINGER_BOX)
  cube box      a held cube at bad_state.NOMINAL_TIP_CUBE (counted only while the gripper is closed)

tool_points(...) samples each box's SURFACE on a grid (spacing <= SPACING), so a point-to-obstacle
SDF hinge with clearance d >= SPACING / 2 catches any box-box approach closer than about d.
"""

import numpy as np

SPACING = 0.015          # m, max spacing of the surface samples

# camera_link in the tip frame (MuJoCo site from the URDF) and its URDF collision box
# (realsense d435 macro: size 0.02505 x 0.09 x 0.025 at xyz (0, -0.0175, 0) in camera_link)
P_TIP_CAM = np.array([0.0175, -0.055, -0.1614])
R_TIP_CAM = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
_CAM_CENTER = P_TIP_CAM + R_TIP_CAM @ np.array([0.0, -0.0175, 0.0])
_CAM_HALF = np.abs(R_TIP_CAM) @ np.array([0.012525, 0.045, 0.0125])


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return (lo + hi) / 2, (hi - lo) / 2


# name: (centre, half-extents) in the tip frame
FIXED_BOXES = {
    "wrist": _box([-0.0425, -0.0440, -0.2180], [0.0425, 0.0376, -0.0710]),
    "cam_mount": _box([-0.0450, -0.0675, -0.1740], [0.0450, -0.0425, -0.1489]),
    # outer + inner knuckles over the whole stroke (they swing down ~8 mm when closing)
    "knuckles": _box([-0.0762, -0.0176, -0.1161], [0.0762, 0.0176, -0.0368]),
    "camera": (_CAM_CENTER, _CAM_HALF),
}
# The fingertips move on the 4-bar linkage: closing moves them in AND down (toward +z, past the tip
# origin by ~4.5 mm on a cube). One finger (x > 0) at effective width w (the measured gap; mirrored
# for the other finger):
#   x in [w/2 - 0.006, w/2 + 0.0335]   (pads squeeze ~6 mm inside w/2 on a cube)
#   y in [-0.0143, 0.0143]
#   z in [zmax(w) - FINGER_HEIGHT, zmax(w)],  zmax piecewise linear in w (+2 mm margin)
# measured over 1000 recorded clutter smoke ticks (widths 0.036-0.085), 2026-11-22.
# The commanded width is 0 when closed, but the fingers stop at the cube (or, empty, further in, which
# only shrinks the footprint): the effective width is clamped to [WIDTH_MIN, WIDTH_MAX].
WIDTH_MAX = 0.085                  # gripper.WIDTH_OPEN
WIDTH_MIN = 0.036                  # fingers closed on a cube (measured gap)
FINGER_BOX = _box([-0.006, -0.0143, -0.0617], [0.0335, 0.0143, 0.0])     # x rel. to w/2, z rel. to zmax(w)
FINGER_ZMAX_W = np.array([0.036, 0.050, 0.065, 0.085])
FINGER_ZMAX_Z = np.array([0.0065, 0.0014, -0.0016, -0.0080])


def effective_width(width):
    return np.clip(width, WIDTH_MIN, WIDTH_MAX)


def finger_offset(width):
    """(x, z) offset of the FINGER_BOX samples at a commanded width."""
    w = effective_width(width)
    return w / 2, np.interp(w, FINGER_ZMAX_W, FINGER_ZMAX_Z)
CUBE_HALF = 0.0225                 # task.CUBE_SIZE / 2
NOMINAL_TIP_CUBE = np.array([-0.0061, -0.0004, 0.0038])   # bad_state.NOMINAL_TIP_CUBE
GRIPPER_THRESHOLD = 0.0425         # bad_state / evaluate: commanded width below this = closed


def box_surface_points(center, half, spacing=SPACING):
    """(N, 3) grid samples on a box's surface (corners and edges included)."""
    axes = [np.linspace(-h, h, max(2, int(np.ceil(2 * h / spacing)) + 1)) for h in half]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    on_face = np.any(np.isclose(np.abs(g), half, atol=1e-9), axis=1)
    return g[on_face] + center


def tool_model(spacing=SPACING):
    """Sample points of the tool in the tip frame:
      fixed   (Nf, 3)  fixed boxes
      finger  (Ng, 3)  ONE finger (x > 0) before its width offset: + (finger_offset(w)[0], 0,
                       finger_offset(w)[1]); the other finger mirrors x
      cube    (Nc, 3)  a held cube's surface
    plus "groups": {name: slice into fixed} for reporting."""
    fixed, groups, n = [], {}, 0
    for name, (c, h) in FIXED_BOXES.items():
        pts = box_surface_points(c, h, spacing)
        groups[name] = slice(n, n + len(pts))
        n += len(pts)
        fixed.append(pts)
    return {"fixed": np.concatenate(fixed), "finger": box_surface_points(*FINGER_BOX, spacing),
            "cube": box_surface_points(NOMINAL_TIP_CUBE, np.full(3, CUBE_HALF), spacing), "groups": groups}


def finger_points(finger, width):
    """Both fingers' points (2 Ng, 3) in the tip frame at a commanded width."""
    dx, dz = finger_offset(float(width))
    right = finger + [dx, 0.0, dz]
    left = right * [-1.0, 1.0, 1.0]
    return np.concatenate([right, left])


def tool_points_world(pos, R, width, model=None, holding=False):
    """World points of the whole tool for one tip pose (numpy reference implementation)."""
    model = model or tool_model()
    local = [model["fixed"], finger_points(model["finger"], width)]
    if holding:
        local.append(model["cube"])
    local = np.concatenate(local)
    return local @ np.asarray(R).T + np.asarray(pos)


def box_sdf(points, T, half):
    """Signed distance (N,) from world points to a box with world pose T (4x4, centre) and half-extents."""
    local = (np.asarray(points) - T[:3, 3]) @ T[:3, :3]
    q = np.abs(local) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(q.max(axis=-1), 0.0)
    return outside + inside


def min_clearance(points, boxes):
    """Smallest signed distance from points to any (T, half) box; +inf without boxes."""
    if not boxes:
        return np.inf
    return float(min(box_sdf(points, T, h).min() for T, h in boxes))
