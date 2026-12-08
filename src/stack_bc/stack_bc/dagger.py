"""DAgger rollouts: the policy drives, a bad-state gate hands control to the scripted expert, the
expert's corrections are recorded as labels (sim + scripts/policy_server.py must be running).

  python3 -m stack_bc.dagger --out ~/data/stack_bc/dagger_iter1.zarr --episodes 100 [--seed 1000]
      [--gate-config ~/data/eval/gate_config.json] [--max-time 90] [--segment subgoal|finish]
      [--max-interventions 6] [--force-takeover-at S] [--expert-only] [--port 5555]

HG-DAgger with an automatic gate (bad_state.Gate) instead of a human:
  * Layouts are fresh: seeds from --seed on (default 1000, far from the v2 demos' 0..312 and so
    from the 30 validation layouts), drawn by env.sample_layout as collect does, uniform cube
    colours (the v2 demos' --uniform-cubes); the next unused seed is stored in attrs["next_seed"]
    so re-running on the same --out resumes.
  * Policy ticks run exactly as evaluate --exec interp (ObsHistory, schedule_chunk on the
    InterpolationController, every --steps-per-inference ticks, gripper snapped open / closed), so
    the visited states are the deployment's.
  * Every policy tick, the gate checks the state and the gripper command the policy is about to
    send (a bad release is vetoed). On a takeover: the executor, the controller and the virtual
    teleoperator (teleop.StreamedMotion, noise off) are synced to the MEASURED pose, and
    expert.RecoveryExpert runs one sub-goal in a worker thread; each tick then issues the
    operator's command COMMAND_LEAD before the tick and records it as the action - exactly
    collect --exec interp's recording. When the segment returns, the gate restarts its timers and
    the policy is queried at once (handback).
  * abort verdicts (irrecoverable states) and expert failures end the episode; a failed segment's
    ticks are not labelled. Episodes end on success (any order, held SUCCESS_HOLD_TICKS), --max-time,
    or --max-interventions.
  * ALL episodes are written (demo format + data/intervention, data/label_mask, the per-episode
    meta in recorder.py); training uses only label_mask ticks (dp/stack_dp/stack_image_dataset.py).

Several experts (notes/multi_expert.md, step 2; expert_pool.py):
  --expert-pool nominal,fast --select min_cost|random|fixed:<name> [--switch-margin 0.1]
  [--fail-cost 30] [--p-fail ~/data/eval/expert_pfail.json]
  At each takeover the pool scores every expert's next sub-goal from the measured state (in the
  worker thread, while the arm holds; those ticks are not labelled) and the selected expert runs
  the segment. Recorded: data/expert_id, data/expert_cost, attrs expert="pool", expert_pool,
  expert_select, expert_scoring. The default (--expert-pool nominal) is the single-expert DAgger
  above, unchanged and untagged.

--force-takeover-at S: take over at S s into every episode regardless of the gate (testing the
expert from policy-visited states). --expert-only: no policy at all; the expert runs the whole
task from the scan pose with --segment finish (testing the state-conditioned expert as an oracle;
needs no policy server).
"""

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

from stack_bc import clutter, task
from stack_bc.bad_state import REASONS, Gate, GateConfig, Verdict
from stack_bc.camera import CAMERA_SETTLE, FRONT_IMAGE_TOPIC, WristCamera
from stack_bc.collect import COMMAND_LEAD
from stack_bc.env import StackEnv
from stack_bc.evaluate import (DT, GRIPPER_THRESHOLD, STEPS_PER_INFERENCE, SUCCESS_HOLD_TICKS, ObsHistory,
                               PolicyClient, any_order_success, initial_layout, schedule_chunk)
from stack_bc.executor import EEExecutor, IKFailure
from stack_bc.expert import ExpertAbort, RecoveryExpert
from stack_bc.expert_pool import BALANCE_BY, STAGE_KEYS, ExpertPool
from stack_bc.gripper import WIDTH_CLOSED, WIDTH_OPEN
from stack_bc.interpolation import InterpolationController
from stack_bc.motion import MoveItMotion, PlanningFailure
from stack_bc.oracle import OracleFailure
from stack_bc.randomize import ColorRandomizer, uniform_cube_colors
from stack_bc.recorder import EpisodeBuffer, ReplayWriter
from stack_bc.runtime import SimNode
from stack_bc.scene_gt import GTScene
from stack_bc.teleop import StreamedMotion

SEGMENT_TIMEOUT = 40.0     # s sim; an expert segment running longer is cut and counted as failed
EXPERT_ONLY_INFO = {"n_obs_steps": 2, "n_action_steps": 8, "obs_keys": ["front", "wrist", "proprio"],
                    "inputs": ["front", "wrist", "proprio"]}


class ExpertWorker(threading.Thread):
    def __init__(self, experts, finish, choose=None):
        """experts: {name: RecoveryExpert}. choose: None (a single expert) or a callable returning
        expert_pool.Choice; it runs first, in this thread, while the main loop keeps ticking
        (holding the measured pose); those ticks are flagged by `scoring` and not labelled."""
        super().__init__(daemon=True)
        self.experts, self.finish, self.choose = experts, finish, choose
        self.name_k = next(iter(experts))
        self.expert = experts[self.name_k]
        self.choice = None
        self.skipped = False       # no expert could plan (Choice.feasible False): control goes back to the policy
        self.scoring = threading.Event()
        self.error, self.done = None, threading.Event()
        if choose is not None:
            self.scoring.set()

    def run(self):
        try:
            if self.choose is not None:
                try:
                    self.choice = self.choose()
                    self.name_k = self.choice.name
                    self.expert = self.experts[self.name_k]
                finally:
                    self.scoring.clear()
                if not self.choice.feasible:
                    self.skipped = True
                    return
                if self.choice.pre_lift is not None:     # the pool's back-off lift, then the segment
                    self.expert.escape(*self.choice.pre_lift)
            self.expert.run_segment(finish=self.finish)
        except Exception as exc:     # ExpertAbort / OracleFailure / PlanningFailure / IKFailure / stream stop
            self.error = exc
        finally:
            self.done.set()


class StreamStopped(RuntimeError):
    pass


def reset_episode(sim, env, ex, motion, rng, colors, start_scan=True, layout=None):
    """collect.home_and_reset for a DAgger episode: home, fresh layout, colours, scan pose.
    layout: (xy, yaw, marker_xy, obstacles) of a recorded episode (--dataset) instead of a sampled one."""
    ex.move_joints(task.HOME_Q, 2.5)
    ex.set_width(WIDTH_OPEN, force=True)
    sim.sleep(2.8)
    if layout is not None:
        xy, yaw, marker_xy, obstacles = layout
    else:
        xy, yaw, marker_xy, obstacles = env.sample_scene(rng)   # obstacles: cluttered world only
    env.reset_world(xy, yaw, marker_xy, obstacles=obstacles)
    if colors is not None:
        colors[0].apply(colors[1])
    motion.forget()
    sim.sleep(0.5)
    if start_scan:
        ex.move_joints(task.SCAN_Q, task.SCAN_MOVE_TIME)
        sim.sleep(task.SCAN_MOVE_TIME + CAMERA_SETTLE)
    return marker_xy


def run_episode(sim, env, ex, ctrl, teleop, scene, client, info, gate_cfg, marker_xy, camera, front_camera, args,
                pool=None, seed=0):
    """One DAgger episode from the current (reset) state. Returns (EpisodeBuffer, result dict).
    pool: expert_pool.ExpertPool (several experts, one chosen per takeover) or None (nominal)."""
    buf = EpisodeBuffer(env.model)
    gate = Gate(gate_cfg, marker_xy=np.asarray(marker_xy))
    if pool is None:
        experts = {"nominal": RecoveryExpert(sim, env, teleop, ex, scene, marker_xy, gate_cfg)}
        choose = None
    else:
        pool.new_episode(seed)
        experts = pool.experts(sim, env, teleop, ex, scene, marker_xy, gate_cfg)
        choose = None if len(experts) == 1 else (lambda: pool.choose(env.snapshot(), marker_xy, gate_cfg))
    names = list(experts)
    seg_expert, seg_costs, seg_stage, scoring_ticks, choices = {}, {}, {}, set(), []
    snap = env.snapshot()
    obstacles0 = snap.obstacles         # cluttered world: a moved / tilted obstacle fails the episode (as evaluate)
    ex.sync(snap.q_arm, snap.ee)
    ctrl.reset(snap.ee, sim.now())
    teleop.reset(snap.ee)
    scene.clear()
    if client is not None:
        client.reset(snap.obstacles)    # boxes for a clearance-guided server (cluttered world)
    history = ObsHistory(info, camera, front_camera)
    period = args.steps_per_inference

    mode = "policy"
    worker, seg, seg_t0, seg_status = None, -1, None, {}
    chunk, targets, query_tick = None, None, 0
    hold, success, reason = 0, False, "timeout"
    first_reason, aborted, latencies = None, False, []
    hand_backs = 0                 # takeovers where no expert could plan (control went back to the policy)
    forced = False
    t_start = t_next = sim.now()
    tick = 0

    def takeover(why):
        nonlocal mode, worker, seg, seg_t0, first_reason
        seg += 1
        if first_reason is None:
            first_reason = why
        s = env.snapshot()
        ex.sync(s.q_arm, s.ee)
        ctrl.reset(s.ee, sim.now())
        teleop.reset(s.ee)
        worker = ExpertWorker(experts, finish=args.segment == "finish", choose=choose)
        worker.start()
        seg_t0, mode = sim.now(), "expert"

    if args.expert_only:
        takeover("expert_only")
    while sim.now() - t_start < args.max_time:
        T_des = None
        if mode == "expert":
            sim.wait_until(t_next - COMMAND_LEAD)
            try:
                T_des = teleop.tick(t_next + DT)
            except IKFailure as exc:
                reason = f"IK (expert): {exc}"
                seg_status[seg] = False
                break
        sim.wait_until(t_next)
        t_next += DT
        snap = env.snapshot()
        frame = history.start(snap) if tick == 0 else history.push(snap)

        if mode == "expert":
            if worker.scoring.is_set():
                scoring_ticks.add(len(buf))       # held while the pool scores: not a label
            buf.record(snap, T_des, ex.width_cmd, image=frame, front=history.front_frame, intervention=seg)
            if worker.choice is not None and seg not in seg_expert:
                c = worker.choice
                seg_expert[seg], seg_costs[seg], seg_stage[seg] = c.name, c.costs, c.stage
                choices.append(c)
                note = (" | NO EXPERT PLANS: handing back to the policy" if not c.feasible else
                        f" | back-off lift {c.pre_lift[0][2, 3] - snap.ee[2, 3]:+.2f} m first"
                        f"{'' if c.pre_lift[1] is None else f' (padding {c.pre_lift[1] * 100:.1f} cm)'}"
                        if c.pre_lift is not None else "")
                print(f"    expert {c.name} for {c.kind} | costs " +
                      ", ".join(f"{n} {v:.1f}" for n, v in c.costs.items()) +
                      f" | scored in {c.score_wall * 1000:.0f} ms wall{note}", flush=True)
            if not worker.done.is_set() and sim.now() - seg_t0 > SEGMENT_TIMEOUT:
                teleop.error = StreamStopped("segment timeout")
                worker.done.wait(5.0)
                seg_status[seg], reason = False, "expert segment timeout"
                break
            if worker.done.is_set() and seg not in seg_status and worker.skipped and args.expert_only:
                seg_status[seg] = False
                reason = "no expert plans (expert-only)"
                break
            if worker.done.is_set() and seg not in seg_status and worker.skipped:
                seg_status[seg] = False           # nothing executed: no labels from this takeover
                hand_backs += 1
                mode, chunk = "policy", None
                gate.handback(snap)
            elif worker.done.is_set() and seg not in seg_status:
                if worker.error is not None:
                    seg_status[seg] = False
                    aborted = isinstance(worker.error, ExpertAbort)
                    reason = (f"expert {'abort' if aborted else 'failure'}: {worker.error} "
                              f"({worker.name_k}, phase {worker.expert.phase})")
                    break
                seg_status[seg] = True
                if not args.expert_only:      # handback; --expert-only keeps holding the last target
                    mode, chunk = "policy", None
                    gate.handback(snap)
        else:
            if chunk is None or tick - query_tick >= period:
                t_obs, query_tick = snap.stamp, tick
                chunk, lat = client.act(history.obs())
                latencies.append(lat)
                try:
                    targets, _ = schedule_chunk(sim, ctrl, chunk, t_obs, t_start)
                except IKFailure as exc:
                    reason = f"IK: {exc}"
                    break
            i = min(tick - query_tick, len(chunk) - 1)
            width = WIDTH_OPEN if chunk[i][9] > GRIPPER_THRESHOLD else WIDTH_CLOSED
            verdict = gate.update(snap, width)
            if args.force_takeover_at is not None and not forced and sim.now() - t_start >= args.force_takeover_at:
                verdict, forced = Verdict("takeover", "forced", True, snap.stamp, "--force-takeover-at"), True
            buf.record(snap, targets[i], width if verdict is None else ex.width_cmd, image=frame,
                       front=history.front_frame, intervention=-1)
            if verdict is not None and verdict.kind == "abort":
                aborted, reason = True, f"abort: {verdict.detail}"
                first_reason = first_reason or "abort"
                break
            if verdict is not None and seg + 1 >= args.max_interventions:
                reason = f"max interventions ({verdict.reason})"
                break
            if verdict is not None:
                print(f"  t {sim.now() - t_start:5.1f}s takeover #{seg + 1}: {verdict.reason} ({verdict.detail})",
                      flush=True)
                takeover(verdict.reason)
            else:
                ex.set_width(width)

        hold = hold + 1 if any_order_success(snap, marker_xy) else 0
        if hold >= SUCCESS_HOLD_TICKS:
            success, reason = True, "ok"
            break
        tick += 1

    if worker is not None and not worker.done.is_set():
        teleop.error = StreamStopped("episode over")      # unblocks the worker's stream wait
        worker.done.wait(5.0)
    disturb = None
    if obstacles0 is not None:
        obstacles1 = env.snapshot().obstacles
        dp, dtilt = clutter.disturbance(obstacles0, obstacles1)
        disturb = dict(moved=float(dp), tilt=float(dtilt), hit=bool(clutter.disturbed(obstacles0, obstacles1)))
        if disturb["hit"] and success:
            success, reason = False, (f"obstacle disturbed (moved {dp * 100:.1f} cm, "
                                      f"tilted {np.degrees(dtilt):.0f} deg); {reason}")
    if seg >= 0 and seg not in seg_status:
        seg_status[seg] = True                            # cut by the episode's end: its labels are valid
    if worker is not None and seg >= 0 and seg not in seg_expert:   # single expert, or cut while scoring
        seg_expert[seg] = worker.name_k
    arrays = buf.arrays()
    iv = arrays.get("intervention", np.full(len(buf), -1, np.int16))
    arrays["intervention"] = iv
    arrays["label_mask"] = np.array([k >= 0 and seg_status.get(int(k), False) and t not in scoring_ticks
                                     for t, k in enumerate(iv)], dtype=bool)
    if pool is not None:
        arrays["expert_id"] = np.array([names.index(seg_expert[int(k)]) if k >= 0 else -1 for k in iv], np.int8)
        nan = np.full(len(names), np.nan, np.float32)
        arrays["expert_cost"] = np.stack([np.array([seg_costs[int(k)][n] for n in names], np.float32)
                                          if k >= 0 and int(k) in seg_costs else nan for k in iv]) \
            if len(iv) else np.zeros((0, len(names)), np.float32)
        # stage key of each tick's takeover (STAGE_KEYS index, -1 = none / other): per-stage label counts
        arrays["expert_stage"] = np.array([STAGE_KEYS.index(seg_stage[int(k)])
                                           if k >= 0 and seg_stage.get(int(k)) in STAGE_KEYS else -1
                                           for k in iv], np.int8)
    label_counts = {}
    if pool is not None:
        for t, k in enumerate(iv):
            if arrays["label_mask"][t]:
                key = (seg_expert[int(k)], seg_stage.get(int(k)))
                label_counts[key] = label_counts.get(key, 0) + 1
    return arrays, dict(success=success, reason=reason, sim_time=sim.now() - t_start, ticks=len(buf),
                        disturb=disturb,
                        label_counts=label_counts, hand_backs=hand_backs,
                        back_offs=sum(c.pre_lift is not None for c in choices),
                        experts_used=[seg_expert.get(k) for k in range(seg + 1)],
                        scoring_ticks=len(scoring_ticks),
                        score_ms=float(np.mean([c.score_wall for c in choices]) * 1000) if choices else float("nan"),
                        n_interventions=seg + 1, expert_ticks=int((iv >= 0).sum()),
                        labelled_ticks=int(arrays["label_mask"].sum()), first_reason=first_reason,
                        aborted=aborted, stale=history.stale,
                        latency_mean=float(np.mean(latencies)) if latencies else float("nan"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000, help="first layout seed of a NEW dataset (ignored on resume)")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--gate-config", default=None, help="GateConfig JSON (data/eval/dagger_gate.py calibrate)")
    parser.add_argument("--max-time", type=float, default=90.0, help="s of sim time per episode")
    parser.add_argument("--segment", choices=("subgoal", "finish"), default="subgoal",
                        help="expert control per takeover: one sub-goal (pick or place) then hand back, or "
                        "the rest of the task")
    parser.add_argument("--max-interventions", type=int, default=6)
    parser.add_argument("--steps-per-inference", type=int, default=STEPS_PER_INFERENCE)
    parser.add_argument("--force-takeover-at", type=float, default=None)
    parser.add_argument("--expert-only", action="store_true")
    parser.add_argument("--dataset", default=None,
                        help="replay the initial layouts of these recorded episodes (evaluate.initial_layout) "
                             "instead of sampling from --seed; with --episode")
    parser.add_argument("--episode", type=int, nargs="+", default=None,
                        help="episode indices in --dataset (sets --episodes)")
    parser.add_argument("--expert-pool", default="nominal",
                        help="comma-separated oracle.EXPERT_PROFILES names labelling the takeovers (expert_pool.py)")
    parser.add_argument("--select", default=None,
                        help="min_cost | min_cost_balanced | random | fixed:<name> "
                             "(default fixed:<first of --expert-pool>)")
    parser.add_argument("--switch-margin", type=float, default=0.1,
                        help="min_cost hysteresis: switch experts only if cheaper by this fraction; "
                             "min_cost_balanced: costs within this fraction are a tie, shared by label count")
    parser.add_argument("--balance-by", choices=BALANCE_BY, default="run",
                        help="min_cost_balanced: share ties by label count over the run, or per stage key "
                             "(pick1 .. place3) so every stage's ties are shared")
    parser.add_argument("--descent-padding", type=float, default=clutter.DESCENT_PADDING,
                        help="cluttered world, expert pool: obstacle padding (m) of the experts' grasp / place "
                             "descents and the lifts after them, scored and executed (transits keep "
                             "clutter.PLAN_PADDING); negative = the full padding")
    parser.add_argument("--back-off", default="0.05,0.10",
                        help="expert pool: lift heights (m) tried when no expert plans from the takeover state; "
                             "'' = none (then such takeovers hand straight back to the policy)")
    parser.add_argument("--fail-cost", type=float, default=30.0, help="s charged per expected failure (p_fail)")
    parser.add_argument("--p-fail", default=None,
                        help='JSON {expert: {"pick": p, "place": p}} of per-sub-goal failure rates')
    args = parser.parse_args()
    if args.expert_only:
        args.segment = "finish"
    if (args.dataset is None) != (args.episode is None):
        parser.error("--dataset and --episode go together")
    if args.dataset is not None:
        args.episodes = len(args.episode)
    pool_names = [n.strip() for n in args.expert_pool.split(",") if n.strip()]
    args.select = args.select or f"fixed:{pool_names[0]}"

    sim = SimNode("stack_bc_dagger")
    env = StackEnv(sim.node, sim.clock)
    if not env.has_station:
        parser.error("DAgger rollouts run in the DP-paper station world (world:=dp_station_mujoco.xml, "
                     "or the cluttered dp_station_clutter_mujoco.xml)")
    ex = EEExecutor(sim.node, env.kin, dt=DT)
    ex.wait_for_servers()
    if not sim.wait_for(env.ready, 10.0):
        raise RuntimeError("no /joint_states or cube poses")
    client = None
    info = EXPERT_ONLY_INFO
    if not args.expert_only:
        client = PolicyClient(args.port)
        info = client.info()
        print(f"policy: {info}", flush=True)
    camera = WristCamera(sim.node)
    front_camera = WristCamera(sim.node, FRONT_IMAGE_TOPIC, name="front")
    if not sim.wait_for(lambda: camera.ready() and front_camera.ready(), 10.0):
        raise RuntimeError("no wrist / front images")
    gate_cfg = GateConfig()
    if args.gate_config:
        with open(os.path.expanduser(args.gate_config)) as f:
            gate_cfg = GateConfig.from_dict(json.load(f))

    motion = MoveItMotion(env.urdf, sim.now)
    scene = GTScene(env, motion.scene_monitor, env.urdf)
    if env.has_clutter:
        motion.detour_world = scene.world      # detour transit profiles route around its obstacles
    ctrl = InterpolationController(ex)
    teleop = StreamedMotion(sim, env, motion, ctrl, dt=DT, noise=False)
    randomizer, rgba = ColorRandomizer(sim.node), uniform_cube_colors()
    pool = None
    if pool_names != ["nominal"] or args.select != "fixed:nominal":
        p_fail = None
        if args.p_fail:
            with open(os.path.expanduser(args.p_fail)) as f:
                p_fail = json.load(f)
        try:
            pool = ExpertPool(pool_names, args.select, motion, teleop, env, scene, p_fail=p_fail,
                              fail_cost=args.fail_cost, switch_margin=args.switch_margin,
                              balance_by=args.balance_by,
                              descent_padding=(args.descent_padding if env.has_clutter and args.descent_padding >= 0
                                               else None),
                              back_off=[float(v) for v in args.back_off.split(",") if v.strip()])
        except ValueError as exc:
            parser.error(str(exc))

    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    # Single nominal expert: untagged, as every earlier DAgger dataset. A pool: expert="pool" + its config.
    writer = ReplayWriter(out, oracle="obj_known", transit="ompl", marker="on", dr="uniform_cubes",
                          order="nearest_marker", noise="off", dwell="off", images="wrist_rgb,front_rgb",
                          start="scan", depth="none", station="dp", exec_mode="interp", source="dagger",
                          expert=None if pool is None else ("pool" if len(pool_names) > 1 else pool_names[0]),
                          clutter="on" if env.has_clutter else "off")
    writer.truncate_partial()
    writer.root.attrs["gate_reasons"] = list(REASONS) + ["forced", "expert_only"]
    writer.root.attrs["gate_config"] = gate_cfg.to_dict()
    if pool is not None:
        for key, value in (("expert_pool", pool_names), ("expert_select", args.select)):
            if writer.n_episodes and writer.root.attrs.get(key) not in (None, value):
                parser.error(f"{out} was collected with {key}={writer.root.attrs[key]}; refusing {value}")
            writer.root.attrs[key] = value
        writer.root.attrs["expert_scoring"] = dict(switch_margin=args.switch_margin, fail_cost=args.fail_cost,
                                                   p_fail=pool.p_fail, balance_by=args.balance_by,
                                                   descent_padding=pool.descent_padding, back_off=list(pool.back_off))
        if writer.n_episodes and "expert_id" in writer.root["data"]:   # resume: min_cost_balanced's counts
            eid = np.asarray(writer.root["data/expert_id"])
            lab = np.asarray(writer.root["data/label_mask"])
            if "expert_stage" in writer.root["data"]:
                stg = np.asarray(writer.root["data/expert_stage"])
                pool.record_labels({(n, STAGE_KEYS[s] if s >= 0 else None): int(((eid == i) & (stg == s) & lab).sum())
                                    for i, n in enumerate(pool_names) for s in range(-1, len(STAGE_KEYS))})
            else:
                pool.record_labels({n: int(((eid == i) & lab).sum()) for i, n in enumerate(pool_names)})
            print(f"resumed label counts: {pool.labels}", flush=True)
    seed = int(writer.root.attrs.get("next_seed", args.seed))
    codes = writer.root.attrs["gate_reasons"]

    totals = dict(ok=0, eps=0, iv=0, labelled=0, ticks=0)
    for k in range(args.episodes):
        t0 = time.time()
        layout, ep_rgba = None, rgba
        if args.dataset is not None:
            ep = args.episode[k]
            xy, yaw, _, rec_marker, rec_rgba, obstacles = initial_layout(args.dataset, ep, env.model)
            layout = (xy, yaw, rec_marker, obstacles)
            ep_rgba = rec_rgba if rec_rgba is not None else rgba
            seed = ep                           # recorded as the episode's "seed": the --dataset index
            print(f"episode {ep} of {args.dataset}", flush=True)
        marker_xy = reset_episode(sim, env, ex, motion, np.random.default_rng(seed), (randomizer, ep_rgba),
                                  layout=layout)
        try:
            arrays, res = run_episode(sim, env, ex, ctrl, teleop, scene, client, info, gate_cfg, marker_xy,
                                      camera, front_camera, args, pool=pool, seed=seed)
        except (PlanningFailure, OracleFailure, ExpertAbort) as exc:   # should be caught inside; be safe
            print(f"seed {seed}: episode crashed: {exc!r}", flush=True)
            writer.root.attrs["next_seed"] = seed + 1
            seed += 1
            continue
        extra = dict(episode_target=np.asarray(marker_xy, dtype=np.float64), episode_rgba=ep_rgba,
                     episode_n_interventions=np.int64(res["n_interventions"]),
                     episode_expert_ticks=np.int64(res["expert_ticks"]),
                     episode_first_reason=np.int64(codes.index(res["first_reason"]) if res["first_reason"] else -1),
                     episode_aborted=bool(res["aborted"]))
        if writer.n_episodes and "expert_stage" in arrays and "expert_stage" not in writer.data:
            arrays.pop("expert_stage")    # resumed dataset from before expert_stage: keep the arrays aligned
        if len(arrays["state"]):
            writer.append_episode(arrays, res["success"], seed, [-1] * task.N_CUBES, extra)
        if pool is not None:      # real labelled ticks per (expert, stage) replace this episode's estimates
            pool.record_labels(res["label_counts"])
        writer.root.attrs["next_seed"] = seed + 1
        totals["eps"] += 1
        totals["ok"] += res["success"]
        totals["iv"] += res["n_interventions"]
        totals["labelled"] += res["labelled_ticks"]
        totals["ticks"] += res["ticks"]
        print(f"seed {seed}: {'SUCCESS' if res['success'] else 'FAIL'} ({res['reason']}) | {res['sim_time']:.1f}s sim, "
              f"{time.time() - t0:.0f}s wall | interventions {res['n_interventions']} (first: {res['first_reason']}) | "
              f"expert ticks {res['expert_ticks']}, labelled {res['labelled_ticks']}/{res['ticks']} | "
              f"stale frames {res['stale']} | latency {res['latency_mean'] * 1000:.0f} ms" +
              (f" | obstacles max moved {res['disturb']['moved'] * 1000:.1f} mm, tilt "
               f"{np.degrees(res['disturb']['tilt']):.1f} deg" if res['disturb'] else "") +
              (f" | experts {res['experts_used']}, scoring {res['score_ms']:.0f} ms wall, "
               f"{res['scoring_ticks']} unlabelled scoring ticks, back-offs {res['back_offs']}, "
               f"hand-backs {res['hand_backs']}" if pool is not None else ""), flush=True)
        seed += 1
    print(f"done: {totals['ok']}/{totals['eps']} successes, {totals['iv']} interventions, "
          f"{totals['labelled']}/{totals['ticks']} ticks labelled, dataset {writer.n_episodes} episodes", flush=True)
    return sim, env, motion


if __name__ == "__main__":
    # moveit_py segfaults on teardown (see collect.py): episodes are committed, skip it.
    code, keepalive = 0, None
    try:
        keepalive = main()  # noqa: F841
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
