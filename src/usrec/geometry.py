"""Coordinate frames and transform chains for tracked freehand ultrasound.

Frames involved (all transforms are 4x4 homogeneous, left-multiplied):

    pixel  --T_scale-->  image (mm)  --T_rigid-->  tool  --T_track[i]-->  camera (optical tracker)

* ``T_scale``  : pixel -> mm scaling, diag(sx, sy, 1, 1). From calib_matrix.csv.
* ``T_rigid``  : image (mm) -> tracking tool, the probe calibration. From calib_matrix.csv.
* ``T_track[i]``: tool -> camera for frame i, recorded by the NDI tracker (the ``tforms`` in each .h5).

The quantity every method predicts is the rigid motion of the image plane between two frames,
expressed in image (mm) coordinates:

    T(j <- i) = inv(T_rigid) @ inv(T_track[j]) @ T_track[i] @ T_rigid

It maps a point given in frame i's image coordinates (mm) into frame j's image coordinates (mm).
"Global" transforms use j = 0 (the first frame), "local" transforms use j = i - 1.
These conventions follow the TUS-REC 2024 challenge code, so the metrics are comparable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

H, W = 480, 640  # frame size in pixels (rows, columns)


# ----------------------------------------------------------------------------- calibration

def read_calibration(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (T_scale, T_rigid) from the challenge's calib_matrix.csv."""
    rows = [line.strip().split(",") for line in Path(path).read_text().splitlines() if line.strip()]
    T_scale = np.array(rows[1:5], float)
    T_rigid = np.array(rows[6:10], float)
    return T_scale, T_rigid


def pixel_grid(h: int = H, w: int = W, step: int = 1) -> np.ndarray:
    """Homogeneous pixel coordinates (4, n): x = column, y = row, both 1-based, z = 0.

    Same ordering and 1-based indexing as the challenge's ``reference_image_points``. With ``step > 1``
    the points sit at the centres of step x step blocks, so their average matches the full grid.
    """
    start = 1 + (step - 1) / 2
    ys = np.arange(start, h + 1, step, dtype=float)
    xs = np.arange(start, w + 1, step, dtype=float)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    n = xx.size
    return np.stack([xx.ravel(), yy.ravel(), np.zeros(n), np.ones(n)])


def corner_points(h: int = H, w: int = W) -> np.ndarray:
    """The four image corners as homogeneous pixel coordinates (4, 4)."""
    xs = np.array([1, w, 1, w], float)
    ys = np.array([1, 1, h, h], float)
    return np.stack([xs, ys, np.zeros(4), np.ones(4)])


# ----------------------------------------------------------------------------- transforms

def is_rigid(T: np.ndarray, atol: float = 1e-5) -> bool:
    R = T[..., :3, :3]
    eye = np.broadcast_to(np.eye(3), R.shape)
    return bool(np.allclose(R @ np.swapaxes(R, -1, -2), eye, atol=atol)
                and np.allclose(np.linalg.det(R), 1.0, atol=atol)
                and np.allclose(T[..., 3, :], [0, 0, 0, 1], atol=atol))


def tracked_to_image(T_track: np.ndarray, T_rigid: np.ndarray) -> np.ndarray:
    """Pose of each image plane (mm) in the tracker camera frame: T_track[i] @ T_rigid. Shape (N, 4, 4)."""
    return T_track @ T_rigid


def global_transforms(T_track: np.ndarray, T_rigid: np.ndarray) -> np.ndarray:
    """T(0 <- i) for i = 1..N-1, shape (N-1, 4, 4)."""
    P = tracked_to_image(T_track, T_rigid)
    return np.linalg.inv(P[0])[None] @ P[1:]


def local_transforms(T_track: np.ndarray, T_rigid: np.ndarray) -> np.ndarray:
    """T(i-1 <- i) for i = 1..N-1, shape (N-1, 4, 4)."""
    P = tracked_to_image(T_track, T_rigid)
    return np.linalg.inv(P[:-1]) @ P[1:]


def accumulate(local: np.ndarray) -> np.ndarray:
    """Chain local transforms into global ones: T(0<-i) = T(0<-1) @ T(1<-2) @ ... @ T(i-1<-i)."""
    out = np.empty_like(local)
    acc = np.eye(4)
    for k, T in enumerate(local):
        acc = acc @ T
        out[k] = acc
    return out


def global_to_local(glob: np.ndarray) -> np.ndarray:
    """Inverse of :func:`accumulate`: T(i-1<-i) = inv(T(0<-i-1)) @ T(0<-i)."""
    prev = np.concatenate([np.eye(4)[None], glob[:-1]])
    return np.linalg.inv(prev) @ glob


# ----------------------------------------------------------------------------- 6-DoF parameters

def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def params_to_matrix(p: np.ndarray) -> np.ndarray:
    """6-DoF (rz, ry, rx, tx, ty, tz) in radians / mm -> 4x4. Rotation order R = Rz @ Ry @ Rx ("ZYX")."""
    p = np.asarray(p, float)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    out = np.tile(np.eye(4), (len(p), 1, 1))
    for k, (rz, ry, rx, tx, ty, tz) in enumerate(p):
        out[k, :3, :3] = _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)
        out[k, :3, 3] = (tx, ty, tz)
    return out[0] if single else out


def matrix_to_params(T: np.ndarray) -> np.ndarray:
    """Inverse of :func:`params_to_matrix` (valid away from gimbal lock, i.e. |ry| < 90 deg)."""
    T = np.asarray(T, float)
    single = T.ndim == 2
    T = T[None] if single else T
    R = T[:, :3, :3]
    ry = np.arcsin(np.clip(-R[:, 2, 0], -1, 1))
    rz = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    rx = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    out = np.column_stack([rz, ry, rx, T[:, :3, 3]])
    return out[0] if single else out


# ----------------------------------------------------------------------------- displacement fields

def ddf(transforms: np.ndarray, T_scale: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Displacement (mm) of image points under each transform: (K, 3, n).

    ``points`` are homogeneous pixel coordinates (4, n). For global transforms this is the
    challenge's GP displacement field, for local transforms the LP field.
    """
    p_mm = T_scale @ points
    moved = transforms @ p_mm
    return moved[:, :3, :] - p_mm[None, :3, :]


def landmark_ddf(transforms: np.ndarray, T_scale: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Displacement (mm) of landmarks, (3, L). ``landmarks`` rows are (frame index, x, y) with frame index >= 1.

    ``transforms[k]`` belongs to frame k + 1 (frame 0 is the reference), as in the challenge code.
    """
    lm = np.asarray(landmarks)
    out = np.empty((3, len(lm)))
    for i, (f, x, y) in enumerate(lm):
        p_mm = T_scale @ np.array([x, y, 0.0, 1.0])
        out[:, i] = (transforms[int(f) - 1] @ p_mm)[:3] - p_mm[:3]
    return out


def points_in_reference(glob: np.ndarray, T_scale: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Positions (mm) of the points of frames 1..N-1 in the first frame's image coordinates: (N-1, 3, n)."""
    return (glob @ (T_scale @ points))[:, :3, :]
