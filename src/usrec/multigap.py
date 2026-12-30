"""Multi-gap edge network: one model that estimates T(i <- i+g) for g in GAPS, with an uncertainty per output.

Input for an edge (i, g): five positions p_0..p_4 spread evenly from i to i+g, and at each position the frame
and the one right after it (10 frames). From these the network makes 9 pair tokens:

    5 "local" pairs  (p_k, p_k + 1)   -> how fast the probe moves at that point (speckle decorrelation)
    4 "chord" pairs  (p_k, p_k+1)     -> how the anatomy changed between neighbouring positions

A shared pair CNN encodes every token, a small transformer mixes them together with a gap embedding and the
scan protocol, and the head outputs 6 means (z-scored per gap) and 6 Laplace scales b.

Loss = point error of the edge (mm, divided by sqrt(g) so long gaps don't dominate)
     + w * Laplace negative log-likelihood of the z-scored parameters (|r| / b + log b).

The edges go into usrec.posegraph.solve with sigma = sqrt(2) * b * sd_g * (a per-gap scale fitted on val).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .deep import SEED, _points_mm, params_to_matrix_torch, protocol_vector, seed_everything
from .geometry import matrix_to_params, tracked_to_image

GAPS = (1, 2, 4, 8, 16, 32)
POS = 5


def positions(i: int, g: int) -> np.ndarray:
    """The 5 sampled positions of an edge, then each followed by its next frame: 10 frame indices."""
    p = i + np.floor(np.arange(POS) * g / (POS - 1) + 0.5).astype(int)
    return np.stack([p, p + 1], 1).ravel()


class EdgeData:
    """Random edges from cached scans. Picklable for DataLoader workers (memmaps are reopened, not copied)."""

    def __init__(self, scans, T_rigid: np.ndarray, gaps=GAPS, seed: int = SEED):
        self.scans, self.gaps = scans, tuple(gaps)
        self.poses = [tracked_to_image(s.tforms(), T_rigid) for s in scans]
        self.protos = [protocol_vector(s.protocol) for s in scans]
        self.n = np.array([len(p) for p in self.poses])
        self.frames = [s.frames() for s in scans]
        self.index = np.concatenate([np.column_stack([np.full(n - 2, k), np.arange(n - 2)]) for k, n in enumerate(self.n)])
        self.mu, self.sd = self._stats(seed)

    def __getstate__(self):
        st = self.__dict__.copy()
        st["frames"] = None
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self.frames = [s.frames() for s in self.scans]

    def target(self, k: int, i: int, g: int) -> np.ndarray:
        P = self.poses[k]
        return matrix_to_params(np.linalg.inv(P[i]) @ P[i + g]).astype(np.float32)

    def _stats(self, seed: int):
        rng = np.random.default_rng(seed)
        mu, sd = [], []
        for g in self.gaps:
            t = []
            for _ in range(4000):
                k = rng.integers(len(self.scans))
                if self.n[k] - g - 2 <= 0:
                    continue
                t.append(self.target(k, rng.integers(self.n[k] - g - 1), g))
            t = np.array(t)
            mu.append(t.mean(0))
            sd.append(t.std(0) + 1e-6)
        return np.array(mu, np.float32), np.array(sd, np.float32)

    def __len__(self):
        return len(self.index) * len(self.gaps)

    def __getitem__(self, q):
        w, g_id = divmod(int(q), len(self.gaps))
        k, i = self.index[w]
        g = self.gaps[g_id]
        i = min(int(i), int(self.n[k]) - g - 2)
        x = np.array(self.frames[k][positions(i, g)])
        return x, self.target(k, i, g), np.int64(g_id), self.protos[k]


def build_multigap_model(width: int = 32, n_gaps: int = len(GAPS), n_proto: int = 4, d_model: int = 256,
                         layers: int = 2, heads: int = 8):
    import torch
    import torch.nn as nn

    from .seq import build_seq_model
    enc = build_seq_model(2, width, n_proto, d_model, layers=1, heads=heads).encoder   # same pair CNN as seq.py

    class MultiGapNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = enc
            self.tok_type = nn.Parameter(torch.zeros(1, 2 * POS - 1, d_model))
            nn.init.normal_(self.tok_type, std=0.02)
            self.gap = nn.Embedding(n_gaps, d_model)
            self.proto = nn.Linear(n_proto, d_model)
            layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, 0.1, batch_first=True, norm_first=True)
            self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 12))

        def forward(self, x, g_id, proto):
            b, _, h, w_ = x.shape
            a, a1 = x[:, 0::2], x[:, 1::2]                        # positions, and the frame after each
            first = torch.cat([a, a[:, :-1]], 1)                  # 5 local + 4 chord pairs
            second = torch.cat([a1, a[:, 1:]], 1)
            pairs = torch.stack([first, second, second - first], 2).reshape(-1, 3, h, w_)
            tok = self.encoder(pairs).view(b, 2 * POS - 1, -1)
            tok = tok + self.tok_type + self.gap(g_id)[:, None] + self.proto(proto)[:, None]
            z = self.head(self.mix(tok).mean(1))
            return z[:, :6], z[:, 6:].clamp(-6, 4)                # z-scored mean, log Laplace scale

    return MultiGapNet()


@dataclass
class GapConfig:
    width: int = 32
    epochs: int = 20
    edges_per_epoch: int = 40000
    batch: int = 32
    lr: float = 5e-4
    weight_decay: float = 1e-4
    nll_weight: float = 0.1
    workers: int = 4
    seed: int = SEED
    gaps: tuple = GAPS


def _val_edges(scans, gaps, per_scan: int = 60, seed: int = SEED):
    rng = np.random.default_rng(seed)
    out = []
    for k, s in enumerate(scans):
        n = len(s.tforms())
        for _ in range(per_scan):
            g_id = int(rng.integers(len(gaps)))
            out.append((k, int(rng.integers(n - gaps[g_id] - 1)), g_id))
    return out


def train_multigap(train_scans, val_scans, T_scale, T_rigid, cfg: GapConfig, out_dir: Path, log=print):
    """Trains the edge network; keeps the epoch with the lowest validation edge loss (no pose graph inside)."""
    import torch
    from torch.utils.data import DataLoader, RandomSampler

    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = EdgeData(train_scans, T_rigid, cfg.gaps, cfg.seed)
    np.savez(out_dir / "gap_stats.npz", mu=data.mu, sd=data.sd, gaps=np.array(cfg.gaps))
    vdata = EdgeData(val_scans, T_rigid, cfg.gaps, cfg.seed)
    vedges = _val_edges(val_scans, cfg.gaps)
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(data, batch_size=cfg.batch, drop_last=True, num_workers=cfg.workers, pin_memory=True,
                        sampler=RandomSampler(range(len(data)), num_samples=cfg.edges_per_epoch, generator=gen),
                        persistent_workers=cfg.workers > 0)
    net = build_multigap_model(cfg.width, len(cfg.gaps)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * (cfg.edges_per_epoch // cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    pts = _points_mm(T_scale).to(dev)
    mu_t, sd_t = torch.tensor(data.mu, device=dev), torch.tensor(data.sd, device=dev)
    gap_t = torch.tensor(cfg.gaps, device=dev, dtype=torch.float32)

    def losses(x, y, g, pr):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            z, logb = net(x, g, pr)
        z, logb = z.float(), logb.float()
        p = z * sd_t[g] + mu_t[g]
        err = ((params_to_matrix_torch(p) - params_to_matrix_torch(y)) @ pts)[..., :3, :].norm(dim=-2).mean(-1)
        r = (y - mu_t[g]) / sd_t[g] - z
        nll = (r.abs() / logb.exp() + logb).mean(-1)
        return err, nll

    best, hist = np.inf, []
    for ep in range(cfg.epochs):
        net.train()
        t0, tot, tn, nb = time.time(), 0.0, 0.0, 0
        for x, y, g, pr in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0
            y, g, pr = y.to(dev).float(), g.to(dev), pr.to(dev).float()
            err, nll = losses(x, y, g, pr)
            loss = (err / gap_t[g].sqrt()).mean() + cfg.nll_weight * nll.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
            tn += float(nll.mean().detach())
            nb += 1
        net.eval()
        verr = {g: [] for g in cfg.gaps}
        vn = []
        with torch.no_grad():
            for b in range(0, len(vedges), 64):
                items = [_item(vdata, *e) for e in vedges[b:b + 64]]
                x = torch.tensor(np.stack([it[0] for it in items]), device=dev).float() / 255.0
                y = torch.tensor(np.stack([it[1] for it in items]), device=dev)
                g = torch.tensor([it[2] for it in items], device=dev)
                pr = torch.tensor(np.stack([it[3] for it in items]), device=dev)
                err, nll = losses(x, y, g, pr)
                for gi, e in zip(g.tolist(), err.tolist()):
                    verr[cfg.gaps[gi]].append(e)
                vn += nll.tolist()
        rec = {"epoch": ep + 1, "train_loss": tot / nb, "train_nll": tn / nb, "minutes": (time.time() - t0) / 60,
               **{f"val_err_g{g}": float(np.mean(v)) for g, v in verr.items()}, "val_nll": float(np.mean(vn))}
        score = float(np.mean([np.mean(v) / np.sqrt(g) for g, v in verr.items()]))
        rec["val_score"] = score
        torch.save(net.state_dict(), out_dir / "last.pt")
        if score < best:
            best = score
            torch.save(net.state_dict(), out_dir / "best.pt")
        hist.append(rec)
        log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
    return net, hist


def _item(data: EdgeData, k: int, i: int, g_id: int):
    g = data.gaps[g_id]
    return (np.array(data.frames[k][positions(i, g)]), data.target(k, i, g), g_id, data.protos[k])


def predict_edges(net, scan, mu, sd, gaps, dev: str, stride_div: int = 4, batch: int = 64):
    """All edges of one scan: gap-1 at every frame, gap g every max(1, g // stride_div) frames.

    Returns (i, g, params (E, 6), b (E, 6)) with b the Laplace scale in parameter units (not z-scored)."""
    import torch
    fr = scan.frames()
    n = len(fr)
    pr = torch.tensor(protocol_vector(scan.protocol), device=dev)[None]
    jobs = []
    for g_id, g in enumerate(gaps):
        st = max(1, g // stride_div)
        last = n - g - 1          # the last position's "next" frame is clamped to the final frame
        if last < 0:
            continue
        starts = np.unique(np.r_[np.arange(0, last + 1, st), last])
        jobs += [(int(i), g_id) for i in starts]
    I, G, P, B = [], [], [], []
    net.eval()
    with torch.no_grad():
        for b0 in range(0, len(jobs), batch):
            jb = jobs[b0:b0 + batch]
            x = np.stack([fr[np.minimum(positions(i, gaps[g]), n - 1)] for i, g in jb])
            x = torch.tensor(x, device=dev).float() / 255.0
            g = torch.tensor([g for _, g in jb], device=dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z, logb = net(x, g, pr.expand(len(jb), -1))
            gi = g.cpu().numpy()
            P.append(z.float().cpu().numpy() * sd[gi] + mu[gi])
            B.append(np.exp(logb.float().cpu().numpy()) * sd[gi])
            I += [i for i, _ in jb]
            G += [gaps[k] for _, k in jb]
    return np.array(I), np.array(G), np.concatenate(P), np.concatenate(B)
