"""The Diffusion Policy paper's UR5 execution path (App. D.0.1), for demos and policy alike.

PoseTrajectoryInterpolator is copied verbatim from real-stanford/diffusion_policy
(diffusion_policy/common/pose_trajectory_interpolator.py @ 5ba07ac, MIT license): position
linearly interpolated, orientation slerped, between timestamped waypoints; schedule_waypoint
splices a new waypoint onto the trajectory being executed and stretches its segment so the speed
caps hold.

InterpolationController is the sim counterpart of the paper's RTDEInterpolationController
(diffusion_policy/real_world/rtde_interpolation_controller.py): same waypoint scheduling, same
125 Hz sampling, same speed caps (real_env.py: 0.25 m/s and 0.6 rad/s, times the cube diagonal
sqrt(3)). The paper streams interp(t_now) to RTDE servoL every 8 ms; the sim has joint-position
control through JTC only, so each update instead sends the interpolator sampled at 125 Hz (IK per
sample) from now to its last waypoint as ONE positions-only JTC trajectory, stamped with the sim
time it was sampled from. JTC then commands interp(t) at every controller tick (linear between
8 ms samples), on the interpolator's own clock: a past stamp is fine (JTC skips ahead), and the
first point (t = now, the pose already being commanded) means a new trajectory continues from the
commanded state instead of restarting from the measured one. What is NOT reproduced: servoL's
lookahead_time / gain tracking filter inside the UR controller - the sim's position actuators
track the commanded joints with their own dynamics.

Users: collect --exec interp (stack_bc.teleop streams the oracle's planned moves as 10 Hz
waypoints, as the paper's SpaceMouse operator did) and evaluate --exec interp (policy chunks
scheduled as in eval_real_robot.py).
"""

import numbers
from typing import Union

import numpy as np
import scipy.interpolate as si
import scipy.spatial.transform as st
from builtin_interfaces.msg import Time
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from stack_bc.executor import _duration
from stack_bc.kinematics import ARM_JOINTS

FREQUENCY = 125                      # Hz, real_env.py: UR5 CB3 RTDE
MAX_POS_SPEED = 0.25 * np.sqrt(3)    # m/s   (real_env.py: max_pos_speed * cube_diag)
MAX_ROT_SPEED = 0.6 * np.sqrt(3)     # rad/s (real_env.py: max_rot_speed * cube_diag)
MIN_HORIZON = 0.1                    # s; every sent trajectory reaches at least this far ahead,
                                     # so JTC never rejects a hold as "ends in the past"


# ---- verbatim from diffusion_policy/common/pose_trajectory_interpolator.py ----------------------

def rotation_distance(a: st.Rotation, b: st.Rotation) -> float:
    return (b * a.inv()).magnitude()

def pose_distance(start_pose, end_pose):
    start_pose = np.array(start_pose)
    end_pose = np.array(end_pose)
    start_pos = start_pose[:3]
    end_pos = end_pose[:3]
    start_rot = st.Rotation.from_rotvec(start_pose[3:])
    end_rot = st.Rotation.from_rotvec(end_pose[3:])
    pos_dist = np.linalg.norm(end_pos - start_pos)
    rot_dist = rotation_distance(start_rot, end_rot)
    return pos_dist, rot_dist

class PoseTrajectoryInterpolator:
    def __init__(self, times: np.ndarray, poses: np.ndarray):
        assert len(times) >= 1
        assert len(poses) == len(times)
        if not isinstance(times, np.ndarray):
            times = np.array(times)
        if not isinstance(poses, np.ndarray):
            poses = np.array(poses)

        if len(times) == 1:
            # special treatment for single step interpolation
            self.single_step = True
            self._times = times
            self._poses = poses
        else:
            self.single_step = False
            assert np.all(times[1:] >= times[:-1])

            pos = poses[:,:3]
            rot = st.Rotation.from_rotvec(poses[:,3:])

            self.pos_interp = si.interp1d(times, pos,
                axis=0, assume_sorted=True)
            self.rot_interp = st.Slerp(times, rot)

    @property
    def times(self) -> np.ndarray:
        if self.single_step:
            return self._times
        else:
            return self.pos_interp.x

    @property
    def poses(self) -> np.ndarray:
        if self.single_step:
            return self._poses
        else:
            n = len(self.times)
            poses = np.zeros((n, 6))
            poses[:,:3] = self.pos_interp.y
            poses[:,3:] = self.rot_interp(self.times).as_rotvec()
            return poses

    def trim(self,
            start_t: float, end_t: float
            ) -> "PoseTrajectoryInterpolator":
        assert start_t <= end_t
        times = self.times
        should_keep = (start_t < times) & (times < end_t)
        keep_times = times[should_keep]
        all_times = np.concatenate([[start_t], keep_times, [end_t]])
        # remove duplicates, Slerp requires strictly increasing x
        all_times = np.unique(all_times)
        # interpolate
        all_poses = self(all_times)
        return PoseTrajectoryInterpolator(times=all_times, poses=all_poses)

    def drive_to_waypoint(self,
            pose, time, curr_time,
            max_pos_speed=np.inf,
            max_rot_speed=np.inf
        ) -> "PoseTrajectoryInterpolator":
        assert(max_pos_speed > 0)
        assert(max_rot_speed > 0)
        time = max(time, curr_time)

        curr_pose = self(curr_time)
        pos_dist, rot_dist = pose_distance(curr_pose, pose)
        pos_min_duration = pos_dist / max_pos_speed
        rot_min_duration = rot_dist / max_rot_speed
        duration = time - curr_time
        duration = max(duration, max(pos_min_duration, rot_min_duration))
        assert duration >= 0
        last_waypoint_time = curr_time + duration

        # insert new pose
        trimmed_interp = self.trim(curr_time, curr_time)
        times = np.append(trimmed_interp.times, [last_waypoint_time], axis=0)
        poses = np.append(trimmed_interp.poses, [pose], axis=0)

        # create new interpolator
        final_interp = PoseTrajectoryInterpolator(times, poses)
        return final_interp

    def schedule_waypoint(self,
            pose, time,
            max_pos_speed=np.inf,
            max_rot_speed=np.inf,
            curr_time=None,
            last_waypoint_time=None
        ) -> "PoseTrajectoryInterpolator":
        assert(max_pos_speed > 0)
        assert(max_rot_speed > 0)
        if last_waypoint_time is not None:
            assert curr_time is not None

        # trim current interpolator to between curr_time and last_waypoint_time
        start_time = self.times[0]
        end_time = self.times[-1]
        assert start_time <= end_time

        if curr_time is not None:
            if time <= curr_time:
                # if insert time is earlier than current time
                # no effect should be done to the interpolator
                return self
            # now, curr_time < time
            start_time = max(curr_time, start_time)

            if last_waypoint_time is not None:
                # if last_waypoint_time is earlier than start_time
                # use start_time
                if time <= last_waypoint_time:
                    end_time = curr_time
                else:
                    end_time = max(last_waypoint_time, curr_time)
            else:
                end_time = curr_time

        end_time = min(end_time, time)
        start_time = min(start_time, end_time)
        # end time should be the latest of all times except time
        # after this we can assume order (proven by zhenjia, due to the 2 min operations)

        # Constraints:
        # start_time <= end_time <= time (proven by zhenjia)
        # curr_time <= start_time (proven by zhenjia)
        # curr_time <= time (proven by zhenjia)

        # time can't change
        # last_waypoint_time can't change
        # curr_time can't change
        assert start_time <= end_time
        assert end_time <= time
        if last_waypoint_time is not None:
            if time <= last_waypoint_time:
                assert end_time == curr_time
            else:
                assert end_time == max(last_waypoint_time, curr_time)

        if curr_time is not None:
            assert curr_time <= start_time
            assert curr_time <= time

        trimmed_interp = self.trim(start_time, end_time)
        # after this, all waypoints in trimmed_interp is within start_time and end_time
        # and is earlier than time

        # determine speed
        duration = time - end_time
        end_pose = trimmed_interp(end_time)
        pos_dist, rot_dist = pose_distance(pose, end_pose)
        pos_min_duration = pos_dist / max_pos_speed
        rot_min_duration = rot_dist / max_rot_speed
        duration = max(duration, max(pos_min_duration, rot_min_duration))
        assert duration >= 0
        last_waypoint_time = end_time + duration

        # insert new pose
        times = np.append(trimmed_interp.times, [last_waypoint_time], axis=0)
        poses = np.append(trimmed_interp.poses, [pose], axis=0)

        # create new interpolator
        final_interp = PoseTrajectoryInterpolator(times, poses)
        return final_interp


    def __call__(self, t: Union[numbers.Number, np.ndarray]) -> np.ndarray:
        is_single = False
        if isinstance(t, numbers.Number):
            is_single = True
            t = np.array([t])

        pose = np.zeros((len(t), 6))
        if self.single_step:
            pose[:] = self._poses[0]
        else:
            start_time = self.times[0]
            end_time = self.times[-1]
            t = np.clip(t, start_time, end_time)

            pose = np.zeros((len(t), 6))
            pose[:,:3] = self.pos_interp(t)
            pose[:,3:] = self.rot_interp(t).as_rotvec()

        if is_single:
            pose = pose[0]
        return pose

# ---- end of verbatim copy ------------------------------------------------------------------------


def to_pose6(T):
    """4x4 -> [x, y, z, rotvec] (the paper's pose format)."""
    return np.concatenate([T[:3, 3], st.Rotation.from_matrix(T[:3, :3]).as_rotvec()])


def to_matrix(p):
    T = np.eye(4)
    T[:3, 3] = p[:3]
    T[:3, :3] = st.Rotation.from_rotvec(p[3:]).as_matrix()
    return T


def _time_msg(t):
    sec = int(np.floor(t))
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1_000_000_000)


class InterpolationController:
    """RTDEInterpolationController's interpolator + scheduling on top of an EEExecutor (its JTC
    publisher, IK and commanded-state bookkeeping). All times are sim seconds.

    Protocol, as the paper's controller loop: reset() once at the start (interpolator holding the
    current pose), then any number of schedule_waypoint() calls, then publish() to send the
    updated trajectory. Waypoints are world-frame 4x4 tip poses."""

    def __init__(self, ex, frequency=FREQUENCY, max_pos_speed=MAX_POS_SPEED, max_rot_speed=MAX_ROT_SPEED):
        self.ex = ex
        self.frequency = frequency
        self.max_pos_speed = max_pos_speed
        self.max_rot_speed = max_rot_speed
        self.interp = None
        self.last_waypoint_time = None
        self._sched = None    # last sent trajectory: (abs sim times, joint configs), for IK seeding

    def reset(self, T, now):
        """Controller start: hold T (the measured pose; the executor must be synced to it)."""
        self.interp = PoseTrajectoryInterpolator(times=[now], poses=[to_pose6(T)])
        self.last_waypoint_time = now
        self._sched = None

    def schedule_waypoint(self, T, target_time, now):
        """As RTDEInterpolationController's SCHEDULE_WAYPOINT command handled at sim time now
        (curr_time = t_now + dt: the next control tick, as in the paper's loop)."""
        curr_time = now + 1.0 / self.frequency
        self.interp = self.interp.schedule_waypoint(
            pose=to_pose6(T), time=target_time,
            max_pos_speed=self.max_pos_speed, max_rot_speed=self.max_rot_speed,
            curr_time=curr_time, last_waypoint_time=self.last_waypoint_time)
        self.last_waypoint_time = target_time

    @property
    def end_time(self):
        return float(self.interp.times[-1])

    def pose_at(self, t):
        return to_matrix(self.interp(float(t)))

    def _q_at(self, t):
        """Joint configuration the last sent trajectory commands at t (its IK, linear between the
        125 Hz samples as JTC interpolates them); the executor's q_cmd before the first send."""
        if self._sched is None:
            return self.ex.q_cmd
        times, qs = self._sched
        k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
        s = np.clip((t - times[k]) / (times[k + 1] - times[k]), 0.0, 1.0)
        return (1 - s) * qs[k] + s * qs[k + 1]

    def publish(self, now):
        """Send one trajectory stamped now: first the configuration already being commanded at now
        (the paper's loop sent interp(t_now) before handling the commands; the updated interpolator
        starts at curr_time = now + 1/f), then interp(t) for t = now + 1/f, now + 2/f, ... up to its
        last waypoint. Raises executor.IKFailure if a sample has no IK / jumps IK branch."""
        t_end = max(self.end_time, now + MIN_HORIZON)
        n = int(np.ceil((t_end - now) * self.frequency - 1e-9))
        ts = now + np.arange(n + 1) / self.frequency
        poses = self.interp(ts)
        q = self._q_at(now)
        qs = [q]
        for p in poses[1:]:
            q = self.ex.solve(to_matrix(p), q)
            qs.append(q)
        points = [JointTrajectoryPoint(positions=q.tolist(), time_from_start=_duration(t - now))
                  for q, t in zip(qs, ts)]
        msg = JointTrajectory(joint_names=ARM_JOINTS, points=points)
        msg.header.stamp = _time_msg(now)
        self.ex._traj_pub.publish(msg)
        self._sched = (ts, qs)
        self.ex.q_cmd, self.ex.ee_cmd = qs[-1], to_matrix(poses[-1])
