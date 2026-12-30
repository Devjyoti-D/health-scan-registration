"""Pose-graph back end for trackerless freehand ultrasound (model-agnostic).

Nodes are the frames of one scan. An edge (i, j) says "frame j sits at T(i <- j) relative to frame i",
with a per-parameter standard deviation. Edges can come from any model: frame-to-frame steps from a CNN,
long-gap estimates from a multi-gap network, a classic speckle method, an IMU, whatever.

We solve for the chain of local transforms x_1..x_{N-1} that agrees best with every edge:

    min_x  sum_e  0.5 * || r_e(x) / sigma_e ||^2,     r_e = log( T_e^-1  @  T(0<-i)^-1 @ T(0<-j) )

where log() is the small-angle 6-vector (rz, ry, rx, tx, ty, tz) of the residual transform. Global poses
are built with a parallel prefix product (log2(N) batched matmuls) so the whole objective is a few dozen
tensor ops, and L-BFGS on it takes ~1 s per scan on a CPU.

Why it helps: a chain of N small steps turns a tiny per-step bias into a large drift. A single edge over 32
frames measures that stretch in one shot; if its error does not grow like 32 x the step bias, the solver uses
it to pull the chain back (the same idea as loop closure in SLAM, without needing an actual loop).

Input / output use the same conventions as the rest of the package: transforms are 4x4, image-mm frames,
parameter order (rz, ry, rx, tx, ty, tz) with R = Rz @ Ry @ Rx.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Edges:
    """A set of edges for one scan. i < j are frame indices (0-based), T is T(i <- j), sigma per parameter."""
    i: np.ndarray            # (E,)
    j: np.ndarray            # (E,)
    T: np.ndarray            # (E, 4, 4)
    sigma: np.ndarray        # (E, 6)

    @staticmethod
    def concat(parts: list["Edges"]) -> "Edges":
        return Edges(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("i", "j", "T", "sigma")))

    @staticmethod
    def from_steps(local: np.ndarray, sigma) -> "Edges":
        """Frame-to-frame steps (N-1, 4, 4) as gap-1 edges with a shared or per-step sigma."""
        n = len(local)
        s = np.broadcast_to(np.asarray(sigma, float), (n, 6)).copy()
        return Edges(np.arange(n), np.arange(1, n + 1), np.asarray(local, float), s)


def _prefix_product(T):
    """Inclusive prefix product P[k] = T[0] @ T[1] @ ... @ T[k] (Hillis-Steele scan, log2(n) steps)."""
    import torch
    P = T
    d = 1
    while d < len(P):
        P = torch.cat([P[:d], P[:-d] @ P[d:]], 0)
        d *= 2
    return P


def _rigid_inv(T):
    import torch
    R, t = T[..., :3, :3], T[..., :3, 3:]
    Rt = R.transpose(-1, -2)
    top = torch.cat([Rt, -Rt @ t], -1)
    bottom = torch.zeros_like(T[..., 3:, :])
    bottom[..., 3] = 1.0
    return torch.cat([top, bottom], -2)


def _small_log(E):
    """Small-angle 6-vector (rz, ry, rx, tx, ty, tz) of a near-identity rigid transform."""
    import torch
    wx = 0.5 * (E[..., 2, 1] - E[..., 1, 2])
    wy = 0.5 * (E[..., 0, 2] - E[..., 2, 0])
    wz = 0.5 * (E[..., 1, 0] - E[..., 0, 1])
    return torch.stack([wz, wy, wx, E[..., 0, 3], E[..., 1, 3], E[..., 2, 3]], -1)


def global_from_local(x):
    """Local parameters (N-1, 6) -> global poses T(0 <- k) for k = 0..N-1, shape (N, 4, 4)."""
    import torch

    from .deep import params_to_matrix_torch
    P = _prefix_product(params_to_matrix_torch(x))
    eye = torch.eye(4, dtype=x.dtype, device=x.device)[None]
    return torch.cat([eye, P], 0)


def residuals(x, i, j, T_inv, sigma):
    G = global_from_local(x)
    E = T_inv @ _rigid_inv(G[i]) @ G[j]
    return _small_log(E) / sigma


def solve(edges: Edges, init_local: np.ndarray, iters: int = 60, huber: float | None = None,
          return_info: bool = False):
    """Optimise the local transforms (N-1, 4, 4) of one scan against all edges. Returns (N-1, 4, 4).

    init_local: starting chain, normally the gap-1 estimates. huber: optional robust loss threshold
    (in sigma units) so one bad edge can't drag the whole trajectory.
    """
    import torch

    from .geometry import matrix_to_params, params_to_matrix
    dt = torch.float64
    x = torch.tensor(matrix_to_params(init_local), dtype=dt, requires_grad=True)
    i = torch.as_tensor(edges.i, dtype=torch.long)
    j = torch.as_tensor(edges.j, dtype=torch.long)
    T_inv = _rigid_inv(torch.as_tensor(edges.T, dtype=dt))
    sig = torch.as_tensor(edges.sigma, dtype=dt)
    opt = torch.optim.LBFGS([x], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-12)

    def objective():
        r = residuals(x, i, j, T_inv, sig)
        if huber is None:
            return 0.5 * (r ** 2).sum()
        a = r.abs()
        return torch.where(a < huber, 0.5 * a ** 2, huber * (a - 0.5 * huber)).sum()

    def closure():
        opt.zero_grad()
        f = objective()
        f.backward()
        return f

    with torch.no_grad():
        f0 = float(objective())
    opt.step(closure)
    with torch.no_grad():
        f1 = float(objective())
    out = params_to_matrix(x.detach().numpy())
    if return_info:
        return out, {"cost_start": f0, "cost_end": f1, "edges": len(edges.i)}
    return out


def chain_sigma(edges: Edges, n_frames: int, gap: int) -> float:
    """Cheap predicted end-point uncertainty (mm): cover the scan with consecutive edges of one gap and add
    their translation variances, as if their errors were independent. Used to rank scans by risk."""
    sel = (edges.j - edges.i) == gap
    if not sel.any():
        return float("nan")
    start = {int(a): k for k, a in zip(np.where(sel)[0], edges.i[sel])}
    var, pos = 0.0, 0
    while pos in start and pos + gap <= n_frames - 1:
        var += float((edges.sigma[start[pos], 3:] ** 2).sum())
        pos += gap
    return float(np.sqrt(var))
