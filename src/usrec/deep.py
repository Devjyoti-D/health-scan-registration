"""Deep trackerless reconstruction: a CNN that reads a short window of frames and predicts the probe motion.

Input   K consecutive frames (240 x 320, from the 2x cache) stacked as channels, plus the scan protocol
        (plane, direction, shape, arm) as 4 binary flags. The mean-motion baseline uses the same flags.
Output  6-DoF motion (rz, ry, rx, tx, ty, tz) for each of the K-1 frame steps in the window, in
        image-mm coordinates, predicted as z-scores and rescaled with training-set statistics.
Loss    point loss: image corners + centre moved by the predicted vs the true transform, in mm, for every
        step, plus the same for the combined (K-1)-step motion, which penalises errors that would add up.
At inference every step is covered by up to K-1 overlapping windows; their predictions are averaged and
then chained into the full trajectory, exactly like any trackerless system has to.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import corner_points, local_transforms, matrix_to_params, params_to_matrix

SEED = 42
PROTO_KEYS = (("plane", "Per"), ("direction", "DtP"), ("shape", "L"), ("arm", "RH"))


def protocol_vector(protocol: dict) -> np.ndarray:
    return np.array([1.0 if protocol[k] == v else 0.0 for k, v in PROTO_KEYS], np.float32)


def seed_everything(seed: int = SEED) -> None:
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------- torch geometry

def params_to_matrix_torch(p):
    """(..., 6) rz, ry, rx, tx, ty, tz -> (..., 4, 4), R = Rz @ Ry @ Rx (same as geometry.params_to_matrix)."""
    import torch
    rz, ry, rx = p[..., 0], p[..., 1], p[..., 2]
    cz, sz, cy, sy, cx, sx = torch.cos(rz), torch.sin(rz), torch.cos(ry), torch.sin(ry), torch.cos(rx), torch.sin(rx)
    R = torch.stack([
        torch.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], -1),
        torch.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], -1),
        torch.stack([-sy, cy * sx, cy * cx], -1)], -2)
    T = torch.zeros(p.shape[:-1] + (4, 4), dtype=p.dtype, device=p.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = p[..., 3:]
    T[..., 3, 3] = 1.0
    return T


# ----------------------------------------------------------------------------- data

@dataclass
class WindowData:
    """All training windows of a set of cached scans, with targets as 6-DoF parameters."""
    scans: list
    T_rigid: np.ndarray
    K: int = 4
    frames: list = field(default_factory=list)     # memmaps
    params: list = field(default_factory=list)     # (N-1, 6) per scan
    proto: list = field(default_factory=list)
    index: np.ndarray | None = None                # (n_windows, 2): scan id, start frame

    def __post_init__(self):
        idx = []
        for s_id, s in enumerate(self.scans):
            fr = s.frames()
            self.frames.append(fr)
            self.params.append(matrix_to_params(local_transforms(s.tforms(), self.T_rigid)).astype(np.float32))
            self.proto.append(protocol_vector(s.protocol))
            n = len(fr)
            idx.append(np.column_stack([np.full(n - self.K + 1, s_id), np.arange(n - self.K + 1)]))
        self.index = np.concatenate(idx)

    def stats(self) -> tuple[np.ndarray, np.ndarray]:
        allp = np.concatenate(self.params)
        return allp.mean(0), allp.std(0) + 1e-9

    def window(self, s_id: int, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.array(self.frames[s_id][i:i + self.K])  # copy out of the read-only memmap
        return x, self.params[s_id][i:i + self.K - 1], self.proto[s_id]


class TorchWindows:
    """Map-style dataset over a random subset of windows (re-drawn each epoch by the sampler)."""

    def __init__(self, data: WindowData):
        self.d = data

    def __len__(self):
        return len(self.d.index)

    def __getitem__(self, j):
        s_id, i = self.d.index[j]
        x, y, pr = self.d.window(int(s_id), int(i))
        return x, y, pr


# ----------------------------------------------------------------------------- network

def build_model(K: int = 4, width: int = 32, n_proto: int = len(PROTO_KEYS)):
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sk = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                       if (cin != cout or stride != 1) else nn.Identity())

        def forward(self, x):
            return torch.relu(self.b2(self.c2(torch.relu(self.b1(self.c1(x))))) + self.sk(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            # frames and their temporal differences go in together: 2K - 1 channels
            self.stem = nn.Sequential(nn.Conv2d(2 * K - 1, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU())
            self.body = nn.Sequential(Block(w, w, 1), Block(w, 2 * w, 2), Block(2 * w, 2 * w, 1),
                                      Block(2 * w, 4 * w, 2), Block(4 * w, 4 * w, 1),
                                      Block(4 * w, 8 * w, 2), Block(8 * w, 8 * w, 1), Block(8 * w, 8 * w, 2))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(nn.Linear(8 * w + n_proto, 256), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(256, (K - 1) * 6))

        def forward(self, x, proto):
            d = x[:, 1:] - x[:, :-1]
            h = self.pool(self.body(self.stem(torch.cat([x, d], 1)))).flatten(1)
            return self.head(torch.cat([h, proto], 1)).view(len(x), K - 1, 6)

    return Net()


# ----------------------------------------------------------------------------- training

@dataclass
class TrainConfig:
    K: int = 4
    width: int = 32
    epochs: int = 12
    windows_per_epoch: int = 60000
    batch: int = 48
    lr: float = 1e-3
    weight_decay: float = 1e-4
    multi_step_weight: float = 0.5
    workers: int = 4
    seed: int = SEED


def _points_mm(T_scale_full: np.ndarray):
    import torch
    pts = np.concatenate([corner_points(), np.array([[320.5], [240.5], [0.0], [1.0]])], 1)
    return torch.tensor(T_scale_full @ pts, dtype=torch.float32)


def point_loss(pred_p, true_p, pts):
    """Mean distance (mm) between points moved by predicted and true steps, per step and combined."""
    Tp, Tt = params_to_matrix_torch(pred_p), params_to_matrix_torch(true_p)
    single = ((Tp - Tt) @ pts)[..., :3, :].norm(dim=-2).mean()
    Cp, Ct = Tp[:, 0], Tt[:, 0]
    for k in range(1, Tp.shape[1]):
        Cp, Ct = Cp @ Tp[:, k], Ct @ Tt[:, k]
    multi = ((Cp - Ct) @ pts)[..., :3, :].norm(dim=-2).mean()
    return single, multi


def train(train_scans, val_scans, T_scale: np.ndarray, T_rigid: np.ndarray, cfg: TrainConfig,
          out_dir: Path, evaluate_fn=None, log=print):
    """Trains one model; keeps the checkpoint with the best validation GPE (if evaluate_fn is given)."""
    import torch
    from torch.utils.data import DataLoader, RandomSampler

    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = WindowData(train_scans, T_rigid, cfg.K)
    mu, sd = data.stats()
    np.save(out_dir / "param_stats.npy", np.stack([mu, sd]))
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(TorchWindows(data), batch_size=cfg.batch, drop_last=True, num_workers=cfg.workers,
                        sampler=RandomSampler(range(len(data.index)), replacement=False,
                                              num_samples=cfg.windows_per_epoch, generator=gen),
                        persistent_workers=cfg.workers > 0, pin_memory=True)
    net = build_model(cfg.K, cfg.width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * (cfg.windows_per_epoch // cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    pts = _points_mm(T_scale).to(dev)
    mu_t, sd_t = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)
    best, history = np.inf, []
    for ep in range(cfg.epochs):
        net.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y, pr in loader:
            x = x.to(dev, non_blocking=True).float() / 255.0
            y, pr = y.to(dev).float(), pr.to(dev).float()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = net(x, pr)
            p = z.float() * sd_t + mu_t
            single, multi = point_loss(p, y, pts)
            loss = single + cfg.multi_step_weight * multi
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(single.detach())
            nb += 1
        rec = {"epoch": ep + 1, "train_point_mm": tot / nb, "minutes": (time.time() - t0) / 60}
        torch.save(net.state_dict(), out_dir / "last.pt")
        if evaluate_fn is not None:
            rec.update(evaluate_fn(net, val_scans, mu, sd, cfg.K, dev))
            if rec["val_GPE"] < best:
                best = rec["val_GPE"]
                torch.save(net.state_dict(), out_dir / "best.pt")
        history.append(rec)
        log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
    return net, history


# ----------------------------------------------------------------------------- inference

def predict_scan(net, scan, mu: np.ndarray, sd: np.ndarray, K: int, dev: str, batch: int = 64) -> np.ndarray:
    """Local transforms (N-1, 4, 4) for a whole scan: overlapping windows, averaged per step."""
    import torch
    fr = scan.frames()
    n = len(fr)
    pr = torch.tensor(protocol_vector(scan.protocol), device=dev)[None]
    acc = np.zeros((n - 1, 6))
    cnt = np.zeros(n - 1)
    net.eval()
    starts = np.arange(n - K + 1)
    with torch.no_grad():
        for b in range(0, len(starts), batch):
            ss = starts[b:b + batch]
            x = torch.tensor(np.stack([fr[i:i + K] for i in ss]), device=dev).float() / 255.0
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                z = net(x, pr.expand(len(ss), -1))
            p = z.float().cpu().numpy() * sd + mu
            for j, i in enumerate(ss):
                acc[i:i + K - 1] += p[j]
                cnt[i:i + K - 1] += 1
    return params_to_matrix(acc / cnt[:, None])
