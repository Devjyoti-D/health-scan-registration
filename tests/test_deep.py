import numpy as np
import pytest

torch = pytest.importorskip("torch")

from usrec.deep import build_model, params_to_matrix_torch, point_loss, protocol_vector  # noqa: E402
from usrec.geometry import params_to_matrix  # noqa: E402


def test_torch_params_match_numpy():
    p = np.array([[0.1, -0.2, 0.3, 1.0, -2.0, 3.0], [-0.01, 0.005, 0.02, 0.3, 0.0, -0.4]])
    np.testing.assert_allclose(params_to_matrix_torch(torch.tensor(p)).numpy(), params_to_matrix(p), atol=1e-12)


def test_point_loss_zero_for_perfect_prediction_and_positive_otherwise():
    pts = torch.tensor(np.array([[0, 100.0], [0, 50.0], [0, 0.0], [1, 1.0]]))
    y = torch.zeros(2, 3, 6, dtype=torch.float64)
    y[..., 5] = 0.35
    s, m = point_loss(y.clone(), y, pts)
    assert float(s) < 1e-12 and float(m) < 1e-12
    p = y.clone()
    p[..., 5] += 0.1
    s, m = point_loss(p, y, pts)
    assert float(s) == pytest.approx(0.1) and float(m) == pytest.approx(0.3)


def test_model_output_shape_and_protocol_flags():
    net = build_model(K=4, width=8)
    out = net(torch.zeros(2, 4, 240, 320), torch.zeros(2, 4))
    assert out.shape == (2, 3, 6)
    assert protocol_vector({"plane": "Per", "direction": "PtD", "shape": "L", "arm": "LH"}).tolist() == [1, 0, 1, 0]


def test_seq_model_shapes_and_grad():
    import torch
    from usrec.seq import build_seq_model
    net = build_seq_model(L=6, width=8, d_model=32, layers=1, heads=4)
    x = torch.rand(2, 6, 60, 80, requires_grad=False)
    out = net(x, torch.zeros(2, 4))
    assert out.shape == (2, 5, 6)
    out.sum().backward()
    assert net.pos.grad is not None


def test_multigap_positions_and_shapes():
    import torch
    from usrec.multigap import build_multigap_model, positions
    p = positions(10, 8)
    assert p.tolist() == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert positions(0, 1).tolist()[-2:] == [1, 2]
    net = build_multigap_model(width=8, d_model=32, heads=4)
    z, logb = net(torch.rand(3, 10, 60, 80), torch.tensor([0, 2, 5]), torch.zeros(3, 4))
    assert z.shape == (3, 6) and logb.shape == (3, 6)
