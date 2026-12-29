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
