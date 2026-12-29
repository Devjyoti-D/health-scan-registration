"""Geometry and metric tests on synthetic probe motions (no dataset needed)."""

import numpy as np
import pytest

from usrec.geometry import (accumulate, corner_points, ddf, global_to_local, global_transforms, is_rigid,
                            landmark_ddf, local_transforms, matrix_to_params, params_to_matrix, pixel_grid,
                            points_in_reference, read_calibration)
from usrec.metrics import drift_curve, point_error, scan_errors

T_SCALE = np.diag([0.229389, 0.220980, 1.0, 1.0])
T_RIGID = params_to_matrix([0.3, -0.4, 1.2, -70.7, -80.6, -46.2])


def synthetic_track(n=60, seed=0):
    """A smooth sweep: the probe slides ~0.3 mm per frame along z with a slow wobble."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    p = np.column_stack([0.02 * np.sin(t / 9), 0.01 * np.cos(t / 7), 0.015 * np.sin(t / 11),
                         5 * np.sin(t / 15), 2 * np.cos(t / 13), 0.3 * t])
    p += rng.normal(0, 1e-3, p.shape)
    base = params_to_matrix([0.5, 0.2, -0.3, 100.0, -50.0, -1500.0])
    return base[None] @ params_to_matrix(p)


def test_params_round_trip():
    p = np.array([[0.1, -0.2, 0.3, 1.0, -2.0, 3.0], [-1.0, 0.5, 2.0, 0.0, 0.0, -9.0]])
    np.testing.assert_allclose(matrix_to_params(params_to_matrix(p)), p, atol=1e-12)
    assert is_rigid(params_to_matrix(p))


def test_global_is_accumulated_local_and_back():
    T = synthetic_track()
    g, l = global_transforms(T, T_RIGID), local_transforms(T, T_RIGID)
    np.testing.assert_allclose(accumulate(l), g, atol=1e-9)
    np.testing.assert_allclose(global_to_local(g), l, atol=1e-9)
    assert is_rigid(g) and is_rigid(l)


def test_reference_frame_points_match_world_positions():
    """A pixel of frame i, mapped to frame 0's image coordinates, lands where the tracker says it is."""
    T = synthetic_track()
    g = global_transforms(T, T_RIGID)
    pts = corner_points()
    world_i = T[1:] @ T_RIGID @ T_SCALE @ pts                       # tracker camera frame, mm
    via_ref = T[0] @ T_RIGID @ np.concatenate([points_in_reference(g, T_SCALE, pts),
                                               np.ones((len(g), 1, 4))], axis=1)
    np.testing.assert_allclose(via_ref, world_i, atol=1e-6)


def test_pixel_grid_matches_challenge_ordering():
    """Same as torch.flip(torch.cartesian_prod(linspace(1,480,480), linspace(1,640,640)).t(), [0])."""
    rows, cols = np.meshgrid(np.arange(1, 481.0), np.arange(1, 641.0), indexing="ij")
    ref = np.stack([cols.ravel(), rows.ravel()])  # flip puts x (column) first
    g = pixel_grid()
    assert g.shape == (4, 480 * 640)
    np.testing.assert_array_equal(g[:2], ref)
    assert np.all(g[2] == 0) and np.all(g[3] == 1)


def test_perfect_prediction_scores_zero_and_identity_scores_motion():
    T = synthetic_track()
    g = global_transforms(T, T_RIGID)
    lm = np.array([[5, 100, 200], [30, 320, 240], [59, 600, 50]])
    e = scan_errors(g, g, T_SCALE, lm)
    assert all(v < 1e-9 for v in e.values())
    ident = np.tile(np.eye(4), (len(g), 1, 1))
    e0 = scan_errors(g, ident, T_SCALE, lm)
    pts = pixel_grid(step=4)
    expect = np.sqrt((ddf(g, T_SCALE, pts) ** 2).sum(1)).mean()  # predicting "no motion" misses all of it
    assert e0["GPE"] == pytest.approx(expect)
    assert e0["GLE"] == pytest.approx(np.sqrt((landmark_ddf(g, T_SCALE, lm) ** 2).sum(0)).mean())
    assert e0["GPE"] > 1.0  # the sweep moves several mm


def test_subsampled_grid_error_is_close_to_full_grid():
    T = synthetic_track(30)
    g = global_transforms(T, T_RIGID)
    pred = g @ params_to_matrix([0.01, -0.02, 0.01, 0.5, -0.3, 0.8])[None]
    full = scan_errors(g, pred, T_SCALE, step=1)["GPE"]
    sub = scan_errors(g, pred, T_SCALE, step=4)["GPE"]
    assert sub == pytest.approx(full, rel=1e-3)


def test_drift_curve_grows_with_a_per_frame_bias():
    T = synthetic_track()
    l = local_transforms(T, T_RIGID)
    biased = l @ params_to_matrix([0, 0, 0, 0, 0, 0.05])[None]  # 0.05 mm too far every frame
    d = drift_curve(accumulate(l), accumulate(biased), T_SCALE)
    # the bias is applied in each frame's own axes, and the frames wobble slightly, so not exactly linear
    assert d[-1] == pytest.approx(0.05 * len(l), rel=1e-3)
    assert np.all(np.diff(d) > 0)


def test_point_error_axis_handling():
    a = np.zeros((2, 3, 5))
    b = np.zeros((2, 3, 5))
    b[:, 0, :] = 3.0
    b[:, 1, :] = 4.0
    assert point_error(a, b) == pytest.approx(5.0)
    assert point_error(a[0], b[0]) == pytest.approx(5.0)


def test_read_calibration(tmp_path):
    csv = ("scaling_from_pixel_to_mm\n0.2,0,0,0\n0,0.3,0,0\n0,0,1,0\n0,0,0,1\n"
           "spatial_calibration_from_image_coordinate_system_to_tracking_tool_coordinate_system\n"
           "1,0,0,1\n0,1,0,2\n0,0,1,3\n0,0,0,1\n")
    f = tmp_path / "calib_matrix.csv"
    f.write_text(csv)
    S, R = read_calibration(f)
    np.testing.assert_allclose(S, np.diag([0.2, 0.3, 1, 1]))
    np.testing.assert_allclose(R[:3, 3], [1, 2, 3])
