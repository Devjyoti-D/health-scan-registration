import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from anchor_length import anchor_end, anchor_length, anchor_pose, centre_mm, end_distance  # noqa: E402
from usrec.geometry import accumulate, params_to_matrix  # noqa: E402
from usrec.selfcal import hat, se3_exp  # noqa: E402

T_SCALE = np.diag([0.229, 0.221, 1.0, 1.0])


def _sweep(n=200, seed=0, bias=0.0):
    rng = np.random.default_rng(seed)
    p = np.zeros((n - 1, 6))
    p[:, 5] = 0.35 + bias + 0.03 * rng.standard_normal(n - 1)
    p[:, 3] = 0.03 * np.sin(np.linspace(0, 4, n - 1)) + bias
    p[:, :3] = 0.001 * rng.standard_normal((n - 1, 3))
    return params_to_matrix(p)


def test_anchors_hit_their_measurement():
    c = centre_mm(T_SCALE)
    truth, pred = _sweep(), _sweep(seed=1, bias=0.02)
    G = accumulate(truth)
    L = float(np.linalg.norm((G[-1] @ c - c)[:3]))
    assert abs(end_distance(anchor_length(pred, c, L), c) - L) < 1e-4
    p_end = (G[-1] @ c)[:3]
    assert np.allclose((accumulate(anchor_end(pred, c, p_end))[-1] @ c)[:3], p_end, atol=1e-6)
    assert np.allclose(accumulate(anchor_pose(pred, G[-1]))[-1], G[-1], atol=1e-6)


def test_se3_exp_is_rigid_and_matches_hat():
    xi = torch.tensor([[0.02, -0.01, 0.03, 1.0, -2.0, 0.5]], dtype=torch.float64)
    T = se3_exp(xi)[0]
    R = T[:3, :3]
    assert torch.allclose(R @ R.T, torch.eye(3, dtype=torch.float64), atol=1e-10)
    assert abs(float(torch.linalg.det(R)) - 1) < 1e-10
    assert torch.allclose(se3_exp(1e-4 * xi)[0], torch.eye(4, dtype=torch.float64) + 1e-4 * hat(xi)[0], atol=1e-7)
