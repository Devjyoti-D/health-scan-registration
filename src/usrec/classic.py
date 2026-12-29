"""Classic trackerless reconstruction: phase correlation in-plane + speckle decorrelation out-of-plane.

This is the pre-deep-learning way of doing freehand 3D ultrasound without a tracker
(Chen et al. 1997; Prager, Gee, Treece, Housden et al. 2003-2007):

* In-plane (x, y) motion between frame i and frame i+k comes from FFT phase correlation with a
  parabolic sub-pixel peak, computed on the central part of the ultrasound fan.
* Out-of-plane (elevational, z) motion comes from how much the speckle pattern has decorrelated.
  Speckle is produced by sub-resolution scatterers, so two frames correlate less the further apart
  their planes are. The image is split into a grid of patches; for each depth band a lookup curve
  "correlation -> elevational distance" is learned from tracked training scans. Distances over the
  grid are then fitted with a plane, which gives the elevational shift and two tilt angles.
* Decorrelation only gives the *size* of the elevational motion, not its sign. The sign is taken from
  the scan protocol (sweep direction), the same information the mean-motion baseline uses.

Everything runs on the 2x downsampled cache (240 x 320, ~0.46 x 0.44 mm pixels).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import matrix_to_params, params_to_matrix

# central region of the fan used for in-plane registration (rows, cols in the 240 x 320 frame)
ROI = (slice(20, 200), slice(70, 250))
# patch grid for decorrelation (rows x cols), inside the fan
GRID_ROWS = np.linspace(30, 190, 5).astype(int)
GRID_COLS = np.linspace(90, 230, 5).astype(int)
PATCH = 24  # half-size in pixels of each decorrelation patch (48 x 48)


def phase_correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Shift (dy, dx) in pixels that moves ``a`` onto ``b``, plus the peak height (0-1, a confidence)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A = np.fft.fft2((a - a.mean()) * win)
    B = np.fft.fft2((b - b.mean()) * win)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9
    r = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    h, w = r.shape

    def sub(c_m, c_0, c_p):
        den = c_m - 2 * c_0 + c_p
        return 0.0 if abs(den) < 1e-12 else 0.5 * (c_m - c_p) / den

    dy = iy + sub(r[(iy - 1) % h, ix], r[iy, ix], r[(iy + 1) % h, ix])
    dx = ix + sub(r[iy, (ix - 1) % w], r[iy, ix], r[iy, (ix + 1) % w])
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    return float(dy), float(dx), float(r[iy, ix])


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def patch_correlations(f0: np.ndarray, f1: np.ndarray, dy: float = 0.0, dx: float = 0.0) -> np.ndarray:
    """NCC of every grid patch between f0 and f1 after undoing the in-plane shift: (rows, cols).

    The shift is undone with sub-pixel (bilinear) accuracy. Rounding it to whole pixels leaves up to
    half a pixel of misalignment, which decorrelates speckle and gets misread as elevational motion.
    """
    sy, sx = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = dy - sy, dx - sx
    out = np.empty((len(GRID_ROWS), len(GRID_COLS)))
    for i, r in enumerate(GRID_ROWS):
        for j, c in enumerate(GRID_COLS):
            p0 = f0[r - PATCH:r + PATCH, c - PATCH:c + PATCH].astype(float)
            q = f1[r - PATCH + sy:r + PATCH + sy + 1, c - PATCH + sx:c + PATCH + sx + 1].astype(float)
            if q.shape != (2 * PATCH + 1, 2 * PATCH + 1):
                out[i, j] = np.nan
                continue
            p1 = ((1 - fy) * (1 - fx) * q[:-1, :-1] + (1 - fy) * fx * q[:-1, 1:]
                  + fy * (1 - fx) * q[1:, :-1] + fy * fx * q[1:, 1:])
            out[i, j] = ncc(p0, p1)
    return out


def patch_centres_mm(T_scale_ds: np.ndarray) -> np.ndarray:
    """Grid patch centres in image mm (x, y), shape (rows, cols, 2)."""
    yy, xx = np.meshgrid(GRID_ROWS + 0.5, GRID_COLS + 0.5, indexing="ij")
    return np.stack([xx * T_scale_ds[0, 0], yy * T_scale_ds[1, 1]], -1)


@dataclass
class DecorrelationCurve:
    """Per depth band: correlation -> elevational distance (mm), learned from tracked pairs."""
    bins: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, 41))
    table: np.ndarray | None = None   # (n_rows, n_bins - 1) median distance per correlation bin

    def fit(self, rho: np.ndarray, dist: np.ndarray) -> "DecorrelationCurve":
        """rho, dist: (n_pairs, rows, cols). Builds a monotone (non-increasing) lookup per depth row."""
        nb = len(self.bins) - 1
        tab = np.full((rho.shape[1], nb), np.nan)
        for i in range(rho.shape[1]):
            r, d = rho[:, i, :].ravel(), dist[:, i, :].ravel()
            ok = np.isfinite(r) & np.isfinite(d)
            idx = np.clip(np.digitize(r[ok], self.bins) - 1, 0, nb - 1)
            for b in range(nb):
                sel = d[ok][idx == b]
                if len(sel) >= 20:
                    tab[i, b] = np.median(sel)
            # fill gaps and force "more correlation = smaller distance"
            v = tab[i]
            good = np.isfinite(v)
            if good.sum() >= 2:
                v = np.interp(np.arange(nb), np.flatnonzero(good), v[good])
            tab[i] = np.minimum.accumulate(v)
        self.table = tab
        return self

    def distance(self, rho: np.ndarray) -> np.ndarray:
        centres = 0.5 * (self.bins[1:] + self.bins[:-1])
        out = np.empty_like(rho)
        for i in range(rho.shape[0]):
            out[i] = np.interp(rho[i], centres, self.table[i])
        return out


def elevational_distances(local_k: np.ndarray, T_scale_ds: np.ndarray) -> np.ndarray:
    """|z| displacement (mm) of every patch centre under the true transform between frame i and i+k."""
    c = patch_centres_mm(T_scale_ds)
    pts = np.concatenate([c, np.zeros(c.shape[:2] + (1,)), np.ones(c.shape[:2] + (1,))], -1)  # (r, c, 4)
    moved = np.einsum("ab,rcb->rca", local_k, pts)
    return np.abs(moved[..., 2])


def fit_plane(dist: np.ndarray, centres: np.ndarray, sign: float) -> tuple[float, float, float]:
    """Least-squares plane z = a + b x + c y through the signed patch distances -> (tz, rot about y, rot about x)."""
    z = sign * dist.ravel()
    x, y = centres[..., 0].ravel(), centres[..., 1].ravel()
    ok = np.isfinite(z)
    A = np.column_stack([np.ones(ok.sum()), x[ok], y[ok]])
    a, b, c = np.linalg.lstsq(A, z[ok], rcond=None)[0]
    # z = a + b x + c y  <=>  small rotations: ry ~ -b (x tilts into z), rx ~ c (y tilts into z)
    return float(a), float(-b), float(c)


@dataclass
class ClassicEstimator:
    k: int = 4                       # frame gap used for each measurement (motion per frame is < 1 pixel)
    curves: dict = field(default_factory=dict)          # image plane ("Per"/"Par") -> DecorrelationCurve
    sign_by_protocol: dict = field(default_factory=dict)

    def fit(self, scans, T_rigid: np.ndarray, T_scale_ds: np.ndarray, pairs_per_scan: int = 40, seed: int = 0):
        """Learn the decorrelation curves (one per image plane) and the elevational sign per protocol.

        Parallel scans sweep in-plane, so their speckle also decorrelates from in-plane motion; a separate
        curve per plane keeps that from being read as elevational distance.
        """
        from .geometry import local_transforms
        rng = np.random.default_rng(seed)
        R, D = {}, {}
        signs: dict = {}
        for s in scans:
            fr, T = s.frames(), s.tforms()
            loc = local_transforms(T, T_rigid)
            n = len(fr)
            key = (s.protocol["plane"], s.protocol["direction"])
            # true k-frame transforms: T(i <- i+k) = loc[i] @ ... @ loc[i+k-1]
            # calibrate with the same frame gap used at prediction time: the lookup is a conditional median
            # E[distance | correlation], which depends on the spread of distances it was learned from
            for i in rng.choice(n - self.k, size=min(pairs_per_scan, n - self.k), replace=False):
                k = self.k
                Tk = np.eye(4)
                for t in range(i, i + k):
                    Tk = Tk @ loc[t]
                dy, dx, _ = phase_correlation(fr[i][ROI].astype(float), fr[i + k][ROI].astype(float))
                R.setdefault(s.protocol["plane"], []).append(patch_correlations(fr[i], fr[i + k], dy, dx))
                D.setdefault(s.protocol["plane"], []).append(elevational_distances(Tk, T_scale_ds))
            signs.setdefault(key, []).append(np.sign(matrix_to_params(loc)[:, 5].mean()))
        self.curves = {pl: DecorrelationCurve().fit(np.array(R[pl]), np.array(D[pl])) for pl in R}
        self.sign_by_protocol = {k: float(np.sign(np.sum(v)) or 1.0) for k, v in signs.items()}
        return self

    def predict(self, scan, T_scale_ds: np.ndarray, sign_x: float = 1.0, sign_y: float = 1.0) -> np.ndarray:
        # sign_x = sign_y = +1 was checked against tracked scans (the other three combinations are far worse)
        """Local transforms (N-1, 4, 4) in image mm. Each step uses frames (i, i+k) and divides by k."""
        fr = scan.frames()
        n = len(fr)
        centres = patch_centres_mm(T_scale_ds)
        sign = self.sign_by_protocol.get((scan.protocol["plane"], scan.protocol["direction"]), 1.0)
        params = np.zeros((n - 1, 6))
        est = []
        for i in range(0, n - self.k):
            a, b = fr[i], fr[i + self.k]
            dy, dx, _ = phase_correlation(a[ROI].astype(float), b[ROI].astype(float))
            rho = patch_correlations(a, b, dy, dx)
            tz, ry, rx = fit_plane(self.curves[scan.protocol["plane"]].distance(rho), centres, sign)
            # phase correlation gives where content moved in the image; the frame moved the opposite way
            tx, ty = -dx * T_scale_ds[0, 0] * sign_x, -dy * T_scale_ds[1, 1] * sign_y
            est.append(np.array([0.0, ry, rx, tx, ty, tz]) / self.k)
        est = np.array(est)
        for i in range(n - 1):
            lo, hi = max(0, i - self.k + 1), min(len(est), i + 1)
            params[i] = est[lo:hi].mean(0) if hi > lo else est[-1]
        return params_to_matrix(params)
