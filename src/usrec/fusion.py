"""State estimation: fusing per-frame motion estimates with a Kalman filter and an RTS smoother.

State     x_t = the probe's motion for step t (6-DoF: rz, ry, rx, tx, ty, tz), i.e. its "velocity".
Process   x_t = x_{t-1} + w_t,  w_t ~ N(0, Q)       hands move smoothly, so velocity changes slowly
Sensors   z_t^(m) = x_t + v_t^(m),  v ~ N(0, R_m)    e.g. m = deep network, classic image registration
All covariances are diagonal, so this is six independent scalar filters, one per motion parameter.

* ``kalman_filter``: causal, uses only past and current frames (what a live system could run).
* ``rts_smoother``: Rauch-Tung-Striebel backward pass, uses the whole scan (offline reconstruction).

Q is learned from how fast the true velocity changes in training scans; each R from the residuals
(estimate - truth) of that sensor on scans it was not trained on.
"""

from __future__ import annotations

import numpy as np


def kalman_filter(measurements: list[np.ndarray], R: list[np.ndarray], Q: np.ndarray,
                  x0: np.ndarray | None = None, P0: np.ndarray | None = None):
    """measurements: list of (T, d) arrays (NaN = missing); R: list of (d,) variances; Q: (d,).

    Returns filtered means (T, d), filtered variances (T, d) and the one-step predictions (needed by RTS).
    """
    T, d = measurements[0].shape
    x = np.zeros(d) if x0 is None else x0.astype(float).copy()
    P = np.full(d, 1e6) if P0 is None else P0.astype(float).copy()
    xf, Pf, xp, Pp = (np.empty((T, d)) for _ in range(4))
    for t in range(T):
        # predict
        P = P + Q
        xp[t], Pp[t] = x, P
        # update with every sensor that has a value at t (sequential updates = joint update for diagonal noise)
        for z, r in zip(measurements, R):
            ok = np.isfinite(z[t])
            if not ok.any():
                continue
            K = P[ok] / (P[ok] + r[ok])
            x[ok] = x[ok] + K * (z[t, ok] - x[ok])
            P[ok] = (1 - K) * P[ok]
        xf[t], Pf[t] = x, P
    return xf, Pf, xp, Pp


def rts_smoother(xf: np.ndarray, Pf: np.ndarray, xp: np.ndarray, Pp: np.ndarray):
    """Rauch-Tung-Striebel smoother for the random-walk model (state transition = identity)."""
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(len(xf) - 2, -1, -1):
        G = Pf[t] / Pp[t + 1]
        xs[t] = xf[t] + G * (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + G * G * (Ps[t + 1] - Pp[t + 1])
    return xs, Ps


def fuse(measurements: list[np.ndarray], R: list[np.ndarray], Q: np.ndarray, smooth: bool = True):
    xf, Pf, xp, Pp = kalman_filter(measurements, R, Q)
    if not smooth:
        return xf, Pf
    return rts_smoother(xf, Pf, xp, Pp)


def process_noise(param_seqs: list[np.ndarray]) -> np.ndarray:
    """Q from true per-frame motion sequences: variance of the frame-to-frame change of each parameter."""
    return np.concatenate([np.diff(p, axis=0) for p in param_seqs]).var(0)


def measurement_noise(est_seqs: list[np.ndarray], true_seqs: list[np.ndarray]) -> np.ndarray:
    """R from a sensor's residuals on held-out scans: variance of (estimate - truth) per parameter."""
    return np.concatenate([e - t for e, t in zip(est_seqs, true_seqs)]).var(0)
