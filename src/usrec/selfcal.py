"""Cross-sweep self-calibration: fix each sweep's drift using the other sweeps of the same arm.

Every subject is scanned with 12 sweeps per arm over the same stretch of forearm. With perfect poses, all 12
reconstructions describe the same anatomy, so each sweep's frames should match the volume built from the
others. A per-sweep bias bends a sweep away from that shared anatomy. So we search, per sweep k, for

    placement X_k (where the sweep sits relative to the others, unknown without a tracker) and
    drift xi_k    (a correction that grows linearly along the sweep: T'(t) = expm(a_t * xi_k) @ T(t), a_t = t / n)

that make every sweep agree with the volume compounded from the others. Only xi_k changes the sweep's own
reconstruction (and its GPE); X_k is a nuisance needed to compare sweeps. No tracker data is used, except
optionally to initialise X_k in oracle runs.

Everything runs in torch on the GPU: the reference volume is splatted (not differentiated), and the sweep
being optimised samples it with trilinear grid_sample, which is differentiable in the sample positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


def hat(xi: torch.Tensor) -> torch.Tensor:
    """se(3) vector (w1, w2, w3, v1, v2, v3) -> 4x4 matrix, batched over leading dims."""
    w, v = xi[..., :3], xi[..., 3:]
    z = torch.zeros_like(w[..., 0])
    W = torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                     torch.stack([w[..., 2], z, -w[..., 0]], -1),
                     torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)
    top = torch.cat([W, v[..., :, None]], -1)
    bottom = torch.zeros(*xi.shape[:-1], 1, 4, dtype=xi.dtype, device=xi.device)
    return torch.cat([top, bottom], -2)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    return torch.linalg.matrix_exp(hat(xi))


@dataclass
class Sweep:
    name: str
    poses: torch.Tensor          # (T, 4, 4) predicted T(0 <- t) in the sweep's own frame-0 mm coordinates
    frames: torch.Tensor         # (T, n_pts) float intensities at the sampled pixels
    alpha: torch.Tensor          # (T,) t / n, the ramp for the drift correction
    place: torch.Tensor = field(default=None)   # (6,) placement in the shared frame (se(3) around init)
    init: torch.Tensor = field(default=None)    # (4, 4) initial placement
    drift: torch.Tensor = field(default=None)   # (6,) drift correction
    end_pose: torch.Tensor = field(default=None)  # (4, 4) predicted pose of the very last frame (full rate)


def world_points(sw: Sweep, pts: torch.Tensor, place=None, drift=None) -> torch.Tensor:
    """(T, n_pts, 3) world coordinates of every sampled pixel of every frame."""
    place = sw.place if place is None else place
    drift = sw.drift if drift is None else drift
    D = se3_exp(sw.alpha[:, None] * drift[None])                 # (T, 4, 4)
    X = sw.init @ se3_exp(place)
    P = X[None] @ D @ sw.poses                                  # (T, 4, 4)
    return (P @ pts)[:, :3].transpose(1, 2)


class RefVolume:
    def __init__(self, xyz: torch.Tensor, val: torch.Tensor, vox: float, blur: float):
        lo = xyz.min(0).values - 4 * vox
        hi = xyz.max(0).values + 4 * vox
        shape = torch.ceil((hi - lo) / vox).long() + 1
        idx = torch.round((xyz - lo) / vox).long()
        flat = (idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2]
        n = int(shape.prod())
        s = torch.zeros(n, device=xyz.device).index_add_(0, flat, val)
        c = torch.zeros(n, device=xyz.device).index_add_(0, flat, torch.ones_like(val))
        s, c = s.view(*shape.tolist()), c.view(*shape.tolist())
        if blur > 0:
            s, c = gaussian_blur3d(s, blur / vox), gaussian_blur3d(c, blur / vox)
        self.vol = torch.where(c > 1e-3, s / c.clamp_min(1e-3), torch.zeros_like(s))[None, None]
        self.cnt = c[None, None]
        self.lo, self.vox, self.shape = lo, vox, shape.to(xyz.dtype)

    def sample(self, xyz: torch.Tensor):
        g = (xyz - self.lo) / self.vox / (self.shape - 1) * 2 - 1      # normalised, axis order (x, y, z)
        g = g.flip(-1).reshape(1, 1, 1, -1, 3)                            # grid_sample wants (W, H, D) = (z, y, x)
        v = F.grid_sample(self.vol, g, align_corners=True, padding_mode="zeros").reshape(-1)
        c = F.grid_sample(self.cnt, g, align_corners=True, padding_mode="zeros").reshape(-1)
        return v, c


def gaussian_blur3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    y = x[None, None]
    y = F.conv3d(F.pad(y, (0, 0, 0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1, 1))
    y = F.conv3d(F.pad(y, (0, 0, r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1, 1))
    y = F.conv3d(F.pad(y, (r, r, 0, 0, 0, 0), mode="replicate"), k.view(1, 1, 1, 1, -1))
    return y[0, 0]


def masked_ncc(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w = w / w.sum().clamp_min(1e-6)
    ma, mb = (w * a).sum(), (w * b).sum()
    da, db = a - ma, b - mb
    return (w * da * db).sum() / torch.sqrt((w * da * da).sum() * (w * db * db).sum() + 1e-9)


@dataclass
class SelfCalConfig:
    levels: tuple = ((4.0, 2.0, 60), (2.0, 1.0, 60), (1.0, 1.0, 60))   # (blur mm, voxel mm, iterations)
    rounds: int = 2
    lr_place: float = 0.01
    lr_drift: float = 0.01
    drift_prior: float = 0.0       # L2 pull of drift towards 0 (in the scaled units below)
    opt_place: bool = True
    opt_drift: bool = True
    rot_scale: float = 0.05        # rad per unit of the rotation parameters
    trans_scale: float = 5.0       # mm per unit of the translation parameters


def _scaled(p: torch.Tensor, cfg: SelfCalConfig) -> torch.Tensor:
    s = torch.tensor([cfg.rot_scale] * 3 + [cfg.trans_scale] * 3, dtype=p.dtype, device=p.device)
    return p * s


def calibrate(sweeps: list[Sweep], pts: torch.Tensor, cfg: SelfCalConfig, log=None) -> list[dict]:
    """Alternating optimisation: each sweep in turn against the volume of all the others."""
    dev = pts.device
    raw = {s.name: (torch.zeros(6, device=dev, dtype=pts.dtype), torch.zeros(6, device=dev, dtype=pts.dtype))
           for s in sweeps}
    hist = []
    for rnd in range(cfg.rounds):
        for blur, vox, iters in cfg.levels:
            for k, sw in enumerate(sweeps):
                with torch.no_grad():
                    others = [o for o in sweeps if o is not sw]
                    xyz = torch.cat([world_points(o, pts, _scaled(raw[o.name][0], cfg), _scaled(raw[o.name][1], cfg))
                                     .reshape(-1, 3) for o in others])
                    val = torch.cat([o.frames.reshape(-1) for o in others])
                    ref = RefVolume(xyz, val, vox, blur)
                p_place = raw[sw.name][0].clone().requires_grad_(cfg.opt_place)
                p_drift = raw[sw.name][1].clone().requires_grad_(cfg.opt_drift)
                params = [q for q, on in ((p_place, cfg.opt_place), (p_drift, cfg.opt_drift)) if on]
                opt = torch.optim.Adam(params, lr=cfg.lr_place)
                target = sw.frames.reshape(-1)
                first = last = None
                for it in range(iters):
                    opt.zero_grad()
                    xyz_k = world_points(sw, pts, _scaled(p_place, cfg), _scaled(p_drift, cfg)).reshape(-1, 3)
                    v, c = ref.sample(xyz_k)
                    w = (c > 0.5).to(v.dtype) * c.clamp(max=1.0)
                    score = masked_ncc(v, target, w)
                    loss = -score + cfg.drift_prior * (p_drift ** 2).sum()
                    loss.backward()
                    opt.step()
                    first = float(score) if first is None else first
                    last = float(score)
                raw[sw.name] = (p_place.detach(), p_drift.detach())
                hist.append({"round": rnd, "blur": blur, "sweep": sw.name, "ncc0": first, "ncc1": last})
                if log:
                    log(f"r{rnd} blur{blur} {sw.name}: ncc {first:.4f} -> {last:.4f}")
    for sw in sweeps:
        sw.place = _scaled(raw[sw.name][0], cfg)
        sw.drift = _scaled(raw[sw.name][1], cfg)
    return hist


def pair_points(out: Sweep, back: Sweep, pts: torch.Tensor, xi_o: torch.Tensor, xi_b: torch.Tensor):
    """World points of an out-and-back pair. World = first frame of the outgoing sweep.

    The return sweep starts where the outgoing one ended (one continuous recording), so its placement is the
    outgoing sweep's corrected end pose: nothing about the placement has to be guessed or tracked.
    """
    Do = se3_exp(out.alpha[:, None] * xi_o[None])
    Po = Do @ out.poses
    end = se3_exp(xi_o) @ out.end_pose
    Db = se3_exp(back.alpha[:, None] * xi_b[None])
    Pb = end[None] @ Db @ back.poses
    f = lambda P: (P @ pts)[:, :3].transpose(1, 2).reshape(-1, 3)  # noqa: E731
    return f(Po), f(Pb)


def calibrate_pair(out: Sweep, back: Sweep, pts: torch.Tensor, cfg: SelfCalConfig, rebuild: int = 10, log=None):
    """Fit drift corrections for an out-and-back pair so that each pass agrees with the other's volume."""
    dev, dt = pts.device, pts.dtype
    p = torch.zeros(12, device=dev, dtype=dt, requires_grad=True)
    opt = torch.optim.Adam([p], lr=cfg.lr_drift)
    to, tb = out.frames.reshape(-1), back.frames.reshape(-1)
    hist = []
    for blur, vox, iters in cfg.levels:
        for it in range(iters):
            xi_o, xi_b = _scaled(p[:6], cfg), _scaled(p[6:], cfg)
            if it % rebuild == 0:
                with torch.no_grad():
                    xo, xb = pair_points(out, back, pts, xi_o, xi_b)
                    vol_o, vol_b = RefVolume(xo, to, vox, blur), RefVolume(xb, tb, vox, blur)
            opt.zero_grad()
            xo, xb = pair_points(out, back, pts, xi_o, xi_b)
            vb, cb = vol_o.sample(xb)
            vo, co = vol_b.sample(xo)
            s1 = masked_ncc(vb, tb, (cb > 0.5).to(dt) * cb.clamp(max=1.0))
            s2 = masked_ncc(vo, to, (co > 0.5).to(dt) * co.clamp(max=1.0))
            score = 0.5 * (s1 + s2)
            loss = -score + cfg.drift_prior * (p ** 2).sum()
            loss.backward()
            opt.step()
            hist.append(float(score.detach()))
    out.drift = _scaled(p[:6].detach(), cfg)
    back.drift = _scaled(p[6:].detach(), cfg)
    if log:
        log(f"{out.name}: ncc {hist[0]:.4f} -> {hist[-1]:.4f}")
    return hist


def _about(c: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Apply the rigid motions M (B, 4, 4) about the point c instead of the origin."""
    T = torch.eye(4, device=M.device, dtype=M.dtype).repeat(len(M), 1, 1)
    T[:, :3, 3] = c - (M[:, :3, :3] @ c)
    return T @ M


@torch.no_grad()
def search_placement(xyz: torch.Tensor, val: torch.Tensor, ref: RefVolume, init: torch.Tensor,
                     t_range: float = 40.0, t_step: float = 8.0, r_range: float = 0.2, r_step: float = 0.1,
                     top: int = 5, chunk: int = 512) -> list[tuple[float, torch.Tensor]]:
    """Exhaustive coarse search of the rigid placement of a point set (in its own frame) inside ref.

    Candidates are init @ (rotation about the set's centroid + translation). Returns the best `top`
    (ncc, 4x4) pairs. Meant for a heavily blurred ref with a few thousand points.
    """
    dev, dt = xyz.device, xyz.dtype
    ts = torch.arange(-t_range, t_range + 1e-6, t_step, device=dev, dtype=dt)
    rs = torch.arange(-r_range, r_range + 1e-6, r_step, device=dev, dtype=dt)
    R = torch.cartesian_prod(rs, rs, rs)
    Tt = torch.cartesian_prod(ts, ts, ts)
    xi_r = torch.cat([R, torch.zeros_like(R)], 1)
    Mr = _about(xyz.mean(0), se3_exp(xi_r))                     # (nR, 4, 4) in the set's own frame
    ph = torch.cat([xyz, torch.ones(len(xyz), 1, device=dev, dtype=dt)], 1).T   # (4, n)
    best = []
    for i in range(len(Mr)):
        base = (init @ Mr[i] @ ph)[:3].T                          # (n, 3) world points for this rotation
        for j in range(0, len(Tt), chunk):
            tt = Tt[j:j + chunk]
            pts = base[None] + tt[:, None]                       # (b, n, 3)
            v, c = ref.sample(pts.reshape(-1, 3))
            v, c = v.view(len(tt), -1), c.view(len(tt), -1)
            w = (c > 0.5).to(dt)
            n = w.sum(1).clamp_min(1)
            ma, mb = (w * v).sum(1) / n, (w * val).sum(1) / n
            da, db = (v - ma[:, None]) * w, (val[None] - mb[:, None]) * w
            r = (da * db).sum(1) / torch.sqrt((da * da).sum(1) * (db * db).sum(1) + 1e-9)
            r = torch.where(n > 0.3 * len(xyz), r, torch.full_like(r, -1.0))   # need real overlap
            k = torch.topk(r, min(top, len(r)))
            for s, q in zip(k.values.tolist(), k.indices.tolist()):
                T = init @ Mr[i]
                T = T.clone()
                T[:3, 3] += tt[q]
                best.append((s, T))
        best = sorted(best, key=lambda x: -x[0])[:top]
    return best


def refine_placement(xyz: torch.Tensor, val: torch.Tensor, ref: RefVolume, init: torch.Tensor, iters: int = 80,
                     lr: float = 0.01, rot_scale: float = 0.05, trans_scale: float = 5.0) -> tuple[float, torch.Tensor]:
    """Gradient refinement of a rigid placement (about the point set's centroid) by masked NCC."""
    dev, dt = xyz.device, xyz.dtype
    c0 = xyz.mean(0)
    p = torch.zeros(6, device=dev, dtype=dt, requires_grad=True)
    sc = torch.tensor([rot_scale] * 3 + [trans_scale] * 3, device=dev, dtype=dt)
    opt = torch.optim.Adam([p], lr=lr)
    ph = torch.cat([xyz, torch.ones(len(xyz), 1, device=dev, dtype=dt)], 1).T
    score = torch.tensor(0.0)
    for _ in range(iters):
        opt.zero_grad()
        M = init @ _about(c0, se3_exp((p * sc)[None]))[0]
        v, c = ref.sample((M @ ph)[:3].T)
        score = masked_ncc(v, val, (c > 0.5).to(dt) * c.clamp(max=1.0))
        (-score).backward()
        opt.step()
    with torch.no_grad():
        M = init @ _about(c0, se3_exp((p * sc)[None]))[0]
    return float(score.detach()), M


def corrected_globals(sw: Sweep) -> np.ndarray:
    """The sweep's own reconstruction after the drift fix: T'(0 <- t) = expm(a_t xi) @ T(0 <- t)."""
    with torch.no_grad():
        D = se3_exp(sw.alpha[:, None] * sw.drift[None])
        return (D @ sw.poses).double().cpu().numpy()


__all__ = ["Sweep", "SelfCalConfig", "calibrate", "corrected_globals", "world_points", "se3_exp", "RefVolume"]
