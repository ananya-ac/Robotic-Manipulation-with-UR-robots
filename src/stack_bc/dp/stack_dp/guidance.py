"""Clearance-guided DDIM sampling for the diffusion policy (continual learning, notes/continual.md).

While the sampler denoises an action chunk, the predicted clean chunk x0 is nudged down the gradient
of an obstacle-clearance cost J, so the policy's chunks keep the tool away from known obstacle
boxes. No weights change. J = 0 whenever every tool point is at least `clear` from every box, and a
step whose J is 0 is left untouched, so far from obstacles the output is bit-identical to unguided.

Cost (all in meters, per chunk; the tool model is stack_dp.guide_geometry):
  R1 tool clearance    sum over executed chunk steps and tool points p of relu(clear - sdf(p))^2;
                       tool points = wrist / camera / knuckle boxes + both fingers at the step's
                       commanded width
  R2 carried cube      the held cube's surface points, weighted by sigmoid((threshold - width) / tau)
                       (gripper commanded closed); width is DETACHED, so guidance can't "open the
                       gripper" to dodge the cost
  R3 swept points      the same points at `sweep` positions between consecutive waypoints (and from
                       the measured tip pose to the first executed waypoint): a 3 cm post can't slip
                       between two 10 Hz waypoints
  R5 smoothness        optional jerk penalty w_jerk * sum ||p[t+1] - 2p[t] + p[t-1]||^2 (trust region:
                       the per-step displacement cap below)
Smoothing (smooth_sigma, chunk steps): the position gradient is filtered with a Gaussian kernel along
the chunk (a PSD preconditioner, as CHOMP's covariant update), so a push at the waypoints that touch
an obstacle becomes a smooth bump of the neighbouring waypoints instead of a kink (measured
2026-11-22: without it, 4 polish steps raised the chunks' peak acceleration 3-20x).
Only POSITIONS are guided by default (rotation and width dims get no update): the grasp yaw is the
policy's most fragile output (multi-expert notes), so guidance moves the tip, never turns it.
guide_rot=True also lets the rotation dims move (ablation).

Mechanics (mode):
  x0     (default) at each guided DDIM step: eps = model(x_t); x0 = (x_t - sqrt(1-a) eps) / sqrt(a),
         clipped; n_inner gradient steps on the unnormalized x0 positions, each scaled to
         lr * grad and capped at max_step (m) per point; then eps' = (x_t - sqrt(a) x0') / sqrt(1-a)
         and the scheduler steps with eps'. No UNet backward.
  dps    the gradient is taken w.r.t. x_t THROUGH the UNet (enable_grad around the model call), then
         mapped to the same physical step (x sqrt(a) * normalizer scale; identity-Jacobian limit =
         x0 mode). About 3x the latency.
  final  unguided sampling, then n_inner * last_k gradient steps on the final chunk (projection).
last_k: guide only the last k DDIM steps (None = all). polish: extra projection steps on the finished
chunk (any mode).

Defaults (DEFAULTS; offline sweep on 48 recorded clutter states, dagger2 e35, 16-step DDIM,
2026-11-22, notes/continual.md): x0, last 6 DDIM steps x 2 inner steps, lr 1.0, max_step 1 cm,
polish 8, smooth_sigma 3. Guiding every DDIM step barely helps (later steps pull the chunk back to
the policy's mode); the polish steps do the work and the smoothing keeps the chunk smooth.

Usage (scripts/policy_server.py): cost = ClearanceCost(boxes, device=...);
policy.conditional_sample = make_guided_sampler(policy, cost, ref, stats, ...) for one
predict_action call. ref = the raw proprio row (pos, rot6d, width) the relative chunk is anchored to.
"""

import time

import numpy as np
import torch

from stack_dp import guide_geometry as gg


# --------------------------------------------------------------------------------------- geometry
def rot6d_to_matrix_t(d6):
    """(..., 6) -> (..., 3, 3); rows convention, Gram-Schmidt on rows (= stack_dp.relative)."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-2)


def chunk_to_world(chunk, ref, relative=True):
    """Chunk (B, T, 10) -> world tip positions (B, T, 3), rotations (B, T, 3, 3), widths (B, T).
    relative: chunk relative to ref (B, 10) as stack_dp.relative.to_relative; else absolute."""
    R = rot6d_to_matrix_t(chunk[..., 3:9])
    if not relative:
        return chunk[..., :3], R, chunk[..., 9]
    R_ref = rot6d_to_matrix_t(ref[:, 3:9])[:, None]
    return chunk[..., :3] + ref[:, None, :3], R_ref @ R, chunk[..., 9]


def box_sdf_t(points, centers, rots, halves):
    """points (..., N, 3); K boxes: centers (K, 3), rots (K, 3, 3) world-from-box, halves (K, 3).
    Returns (..., N, K) signed distances. sqrt with an epsilon: finite gradients on the surface."""
    local = torch.einsum("...nkd,kde->...nke", points[..., :, None, :] - centers, rots)   # (p - c) @ R
    q = local.abs() - halves
    outside = torch.sqrt((q.clamp(min=0.0) ** 2).sum(-1) + 1e-12) - 1e-6
    inside = q.max(dim=-1).values.clamp(max=0.0)
    return outside + inside


# --------------------------------------------------------------------------------------- the cost
class ClearanceCost:
    """J(chunk) for one episode's obstacle boxes. boxes: [(T 4x4 world pose of the box centre,
    half-extents (3,))] (stack_bc.clutter.obstacle_boxes); weights: tool, cube, jerk."""

    def __init__(self, boxes, clear=0.025, sweep=2, w_tool=1.0, w_cube=1.0, w_jerk=0.0, tau=0.003,
                 spacing=gg.SPACING, device="cpu", dtype=torch.float32):
        self.device, self.dtype = torch.device(device), dtype
        T = torch.as_tensor(np.stack([np.asarray(b[0], float) for b in boxes]), dtype=dtype, device=self.device)
        self.centers, self.rots = T[:, :3, 3], T[:, :3, :3]
        self.halves = torch.as_tensor(np.stack([np.asarray(b[1], float) for b in boxes]), dtype=dtype,
                                      device=self.device)
        m = gg.tool_model(spacing)
        t = lambda a: torch.as_tensor(a, dtype=dtype, device=self.device)   # noqa: E731
        self.fixed, self.finger, self.cube = t(m["fixed"]), t(m["finger"]), t(m["cube"])
        self.clear, self.sweep = float(clear), int(sweep)
        self.w_tool, self.w_cube, self.w_jerk, self.tau = float(w_tool), float(w_cube), float(w_jerk), float(tau)
        self.zw, self.zz = t(gg.FINGER_ZMAX_W), t(gg.FINGER_ZMAX_Z)
        # cheap pre-filter: a tool point is never farther than this from the tip
        ext = [self.finger + t([dx, 0.0, dz]) for dx, dz in (gg.finger_offset(w) for w in gg.FINGER_ZMAX_W)]
        self.reach = float(torch.cat([self.fixed, *ext, self.cube]).norm(dim=-1).max())

    def _finger_offset(self, width):
        """(dx, dz) (..., 1) per pose: guide_geometry.finger_offset in torch (width detached)."""
        w = width.detach().clamp(gg.WIDTH_MIN, gg.WIDTH_MAX)
        i = torch.bucketize(w, self.zw[1:-1])
        x0, x1, y0, y1 = self.zw[i], self.zw[i + 1], self.zz[i], self.zz[i + 1]
        return (w / 2)[..., None], (y0 + (w - x0) / (x1 - x0) * (y1 - y0))[..., None]

    def _points(self, pos, R, width):
        """Tool points for poses pos (..., 3), R (..., 3, 3), width (...) [detached] ->
        tool (..., Nt, 3), cube (..., Nc, 3)."""
        dx, dz = self._finger_offset(width)
        dx, dz = dx[..., None], dz[..., None]                    # (..., 1, 1): broadcast over points
        right = self.finger + torch.cat([dx, torch.zeros_like(dx), dz], -1)
        left = right * torch.tensor([-1.0, 1.0, 1.0], dtype=self.dtype, device=self.device)
        fixed = self.fixed.expand(*pos.shape[:-1], *self.fixed.shape)
        local = torch.cat([fixed, right, left], dim=-2)
        to_world = lambda p: torch.einsum("...ij,...nj->...ni", R, p) + pos[..., None, :]   # noqa: E731
        return to_world(local), to_world(self.cube.expand(*pos.shape[:-1], *self.cube.shape))

    def _waypoints(self, pos, R, width, start=None):
        """Interpolate `sweep` extra positions per segment (rotation / width of the segment's end).
        start: (B, 3) measured tip position preceding pos[:, 0] (None: no leading segment)."""
        if self.sweep <= 0:
            return pos, R, width
        if start is None:
            prev, nxt, R_n, w_n = pos[:, :-1], pos[:, 1:], R[:, 1:], width[:, 1:]
        else:
            prev, nxt, R_n, w_n = torch.cat([start[:, None], pos[:, :-1]], 1), pos, R, width
        fr = torch.arange(1, self.sweep + 1, dtype=self.dtype, device=self.device) / (self.sweep + 1)
        mid = prev[:, :, None] + (nxt - prev)[:, :, None] * fr[:, None]                       # (B, S, k, 3)
        B, S = mid.shape[:2]
        mid = mid.reshape(B, S * self.sweep, 3)
        R_m = R_n[:, :, None].expand(B, S, self.sweep, 3, 3).reshape(B, S * self.sweep, 3, 3)
        w_m = w_n[:, :, None].expand(B, S, self.sweep).reshape(B, S * self.sweep)
        return torch.cat([pos, mid], 1), torch.cat([R, R_m], 1), torch.cat([width, w_m], 1)

    def __call__(self, pos, R, width, start=None):
        """pos (B, T, 3), R (B, T, 3, 3), width (B, T): the chunk steps to cost (world).
        Returns J (B,), info {"tool", "cube", "jerk": (B,), "min_clear": (B,) over tool + held cube}."""
        P, RR, W = self._waypoints(pos, R, width, start)
        # pre-filter waypoints farther than reach + clear from every box (their J is exactly 0)
        near_box = (P[..., None, :] - self.centers).norm(dim=-1) - self.halves.norm(dim=-1)   # (B, M, K)
        active = (near_box < self.reach + self.clear).any(-1)                                   # (B, M)
        B = pos.shape[0]
        zero = pos.new_zeros(B)
        info = {"tool": zero.clone(), "cube": zero.clone(), "jerk": zero.clone(),
                "min_clear": pos.new_full((B,), float("inf"))}
        if active.any():
            b_idx, m_idx = active.nonzero(as_tuple=True)
            tool, cube = self._points(P[b_idx, m_idx], RR[b_idx, m_idx], W[b_idx, m_idx])
            sd_t = box_sdf_t(tool, self.centers, self.rots, self.halves)          # (A, Nt, K)
            sd_c = box_sdf_t(cube, self.centers, self.rots, self.halves)          # (A, Nc, K)
            held = torch.sigmoid((gg.GRIPPER_THRESHOLD - W[b_idx, m_idx].detach()) / self.tau)   # (A,)
            v_t = (self.clear - sd_t).clamp(min=0.0).pow(2).sum((-1, -2))
            v_c = (self.clear - sd_c).clamp(min=0.0).pow(2).sum((-1, -2)) * held
            info["tool"] = zero.index_add(0, b_idx, v_t)
            info["cube"] = zero.index_add(0, b_idx, v_c)
            mc = torch.minimum(sd_t.amin((-1, -2)), torch.where(held > 0.5, sd_c.amin((-1, -2)),
                                                                torch.full_like(held, float("inf"))))
            info["min_clear"] = info["min_clear"].scatter_reduce(0, b_idx, mc.detach(), "amin")
        if self.w_jerk > 0 and pos.shape[1] >= 3:
            info["jerk"] = (pos[:, 2:] - 2 * pos[:, 1:-1] + pos[:, :-2]).pow(2).sum((-1, -2))
        J = self.w_tool * info["tool"] + self.w_cube * info["cube"] + self.w_jerk * info["jerk"]
        return J, info


# --------------------------------------------------------------------------------------- sampler
class GuideStats:
    """Per-query record (the server returns it): guided DDIM steps that fired, total inner steps,
    the largest per-point displacement applied (m), J and min clearance of the final chunk."""

    def __init__(self):
        self.fired, self.inner, self.max_disp = 0, 0, 0.0
        self.J_final, self.min_clear_final, self.ms = 0.0, float("inf"), 0.0

    def as_dict(self):
        return {"fired": self.fired, "inner": self.inner, "max_disp": self.max_disp,
                "J_final": self.J_final, "min_clear_final": self.min_clear_final, "ms": self.ms}


DEFAULTS = dict(mode="x0", last_k=6, n_inner=2, lr=1.0, max_step=0.01, polish=8, smooth_sigma=3.0)


def make_guided_sampler(policy, cost, ref, stats=None, mode="x0", last_k=6, n_inner=2, lr=1.0,
                        max_step=0.01, guide_rot=False, relative=True, exec_from=None, polish=8,
                        smooth_sigma=3.0):
    """Replacement for policy.conditional_sample (same signature) with clearance guidance.
    ref: (B, 10) raw proprio of the last obs step (the relative chunk's anchor; also the measured tip
    position that starts the first swept segment). exec_from: first chunk index that is executed /
    costed (default n_obs_steps - 1; earlier steps are the past)."""
    if mode not in ("x0", "dps", "final"):
        raise ValueError(f"guidance mode must be x0, dps or final, not {mode!r}")
    stats = stats if stats is not None else GuideStats()
    nrm = policy.normalizer["action"]
    exec_from = policy.n_obs_steps - 1 if exec_from is None else exec_from
    dims = slice(0, 9) if guide_rot else slice(0, 3)
    ref = ref.to(dtype=torch.float32)

    def chunk_cost(a):
        pos, R, w = chunk_to_world(a[:, exec_from:], ref, relative)
        return cost(pos, R, w, start=ref[:, :3] if relative else None)

    smoother = None
    if smooth_sigma > 0:      # Gaussian kernel over chunk steps (PSD: G g stays a descent direction)
        T = policy.horizon
        i = torch.arange(T, dtype=torch.float32, device=ref.device)
        smoother = torch.exp(-0.5 * ((i[:, None] - i[None, :]) / smooth_sigma) ** 2)

    def physical_step(a, grad_a):
        """a - step (unnormalized chunk), step = lr * grad on the guided dims (smoothed along the chunk
        with smooth_sigma), capped at max_step per chunk step position (rotation dims share the cap's
        scale factor)."""
        g = torch.zeros_like(a)
        g[..., dims] = grad_a[..., dims]
        if smoother is not None:
            g = torch.einsum("ts,bsd->btd", smoother.to(g.dtype), g)
        step = lr * g
        disp = step[..., :3].norm(dim=-1).amax(dim=-1)                      # (B,) largest position move
        factor = torch.where(disp > max_step, max_step / disp.clamp(min=1e-12), torch.ones_like(disp))
        step = step * factor[:, None, None]
        stats.max_disp = max(stats.max_disp, float((step[..., :3].norm(dim=-1).amax())))
        return a - step

    def refine(x0):
        """n_inner gradient steps on a normalized clean chunk x0 (B, T, Da). Returns (x0', fired)."""
        a = nrm.unnormalize(x0)
        fired = False
        for _ in range(n_inner):
            with torch.enable_grad():
                av = a.detach().requires_grad_(True)
                J, _ = chunk_cost(av)
                if not bool((J > 0).any()):
                    break
                (g,) = torch.autograd.grad(J.sum(), av)
            fired = True
            stats.inner += 1
            a = physical_step(a.detach(), g)
        return (nrm.normalize(a).clamp(-1.0, 1.0) if fired else x0), fired

    def sample(condition_data, condition_mask, local_cond=None, global_cond=None, generator=None, **kwargs):
        t_start = time.perf_counter()
        model, scheduler = policy.model, policy.noise_scheduler
        trajectory = torch.randn(condition_data.shape, dtype=condition_data.dtype, device=condition_data.device,
                                 generator=generator)
        scheduler.set_timesteps(policy.num_inference_steps)
        steps = list(scheduler.timesteps)
        k = len(steps) if last_k is None else min(int(last_k), len(steps))
        guided_idx = set(range(len(steps) - k, len(steps))) if mode != "final" else set()
        acp = scheduler.alphas_cumprod.to(trajectory.device)
        for i, t in enumerate(steps):
            trajectory[condition_mask] = condition_data[condition_mask]
            if i in guided_idx and mode == "dps":
                with torch.enable_grad():
                    xt = trajectory.detach().requires_grad_(True)
                    eps = model(xt, t, local_cond=local_cond, global_cond=global_cond)
                    a_t = acp[int(t)]
                    x0 = ((xt - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1.0, 1.0)
                    J, _ = chunk_cost(nrm.unnormalize(x0))
                    fire = bool((J > 0).any())
                    if fire:
                        (gx,) = torch.autograd.grad(J.sum(), xt)
                eps, x0 = eps.detach(), x0.detach()
                if fire:
                    stats.fired += 1
                    stats.inner += 1
                    a = nrm.unnormalize(x0)
                    # normalized x_t gradient -> physical gradient (identity-Jacobian limit = x0 mode)
                    g_a = gx * a_t.sqrt() * _scale(nrm, gx)
                    x0n = nrm.normalize(physical_step(a, g_a)).clamp(-1.0, 1.0)
                    eps = (trajectory - a_t.sqrt() * x0n) / (1 - a_t).sqrt()
                model_output = eps
            else:
                model_output = model(trajectory, t, local_cond=local_cond, global_cond=global_cond)
                if i in guided_idx:
                    a_t = acp[int(t)]
                    x0 = ((trajectory - (1 - a_t).sqrt() * model_output) / a_t.sqrt()).clamp(-1.0, 1.0)
                    x0n, fired = refine(x0)
                    if fired:
                        stats.fired += 1
                        model_output = (trajectory - a_t.sqrt() * x0n) / (1 - a_t).sqrt()
            trajectory = scheduler.step(model_output, t, trajectory, generator=generator, **kwargs).prev_sample
        trajectory[condition_mask] = condition_data[condition_mask]
        if mode == "final":       # obs_as_global_cond policies: the trajectory is the action chunk only
            x0 = trajectory
            for _ in range(k):
                x0n, fired = refine(x0)
                if not fired:
                    break
                stats.fired += 1
                x0 = x0n
            trajectory = x0
        for _ in range(polish):   # extra projection steps on the finished chunk (any mode)
            x0n, fired = refine(trajectory)
            if not fired:
                break
            stats.fired += 1
            trajectory = x0n
        with torch.no_grad():
            J, info = chunk_cost(nrm.unnormalize(trajectory))
        stats.J_final = float(J.max())
        stats.min_clear_final = float(info["min_clear"].min())
        stats.ms = 1000 * (time.perf_counter() - t_start)
        return trajectory

    return sample


def _scale(nrm, like):
    """The action normalizer's per-dim scale (normalized = raw * scale + offset), broadcast like `like`."""
    return nrm.params_dict["scale"].to(like.dtype).to(like.device)
