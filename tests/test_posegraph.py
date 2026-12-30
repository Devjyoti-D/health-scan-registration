import numpy as np
import torch

from usrec.geometry import accumulate, matrix_to_params, params_to_matrix
from usrec.posegraph import Edges, _prefix_product, chain_sigma, solve


def _truth(n=120, seed=0):
    rng = np.random.default_rng(seed)
    p = np.zeros((n - 1, 6))
    p[:, 5] = 0.35 + 0.05 * rng.standard_normal(n - 1)           # sweep out of plane
    p[:, 3] = 0.05 * np.sin(np.linspace(0, 6, n - 1))
    p[:, :3] = 0.002 * rng.standard_normal((n - 1, 3))
    return params_to_matrix(p)


def _long_edges(local, gap, sigma, noise, rng):
    G = np.concatenate([np.eye(4)[None], accumulate(local)])
    ii = np.arange(0, len(local) + 1 - gap, gap // 2)
    T = np.linalg.inv(G[ii]) @ G[ii + gap]
    if noise:
        T = T @ params_to_matrix(rng.normal(0, noise, (len(ii), 6)) * np.array([0.001] * 3 + [1] * 3))
    return Edges(ii, ii + gap, T, np.tile(sigma, (len(ii), 1)))


def test_prefix_product_matches_loop():
    T = torch.tensor(_truth(37))
    P = _prefix_product(T)
    ref = accumulate(T.numpy())
    assert np.allclose(P.numpy(), ref, atol=1e-10)


def test_exact_edges_are_a_fixed_point():
    local = _truth()
    e = Edges.from_steps(local, [1e-3] * 3 + [0.05] * 3)
    out = solve(e, local, iters=5)
    assert np.allclose(out, local, atol=1e-8)


def test_long_edges_remove_step_bias():
    rng = np.random.default_rng(1)
    local = _truth()
    biased = local @ params_to_matrix(np.array([0, 0, 0, 0.0, 0.0, 0.03]))   # +0.03 mm/frame elevational bias
    steps = Edges.from_steps(biased, [1e-3] * 3 + [0.05] * 3)
    longe = _long_edges(local, 16, [2e-3] * 3 + [0.2] * 3, noise=0.05, rng=rng)
    out = solve(Edges.concat([steps, longe]), biased)
    end = lambda L: accumulate(L)[-1, :3, 3]                                  # noqa: E731
    drift_chain = np.linalg.norm(end(biased) - end(local))
    drift_graph = np.linalg.norm(end(out) - end(local))
    assert drift_chain > 3.0
    # least squares splits the bias between the step edges and the long edges by their sigmas, so with these
    # numbers about 60% of the drift should go (not all of it: the steps' sigma claims they are unbiased)
    assert drift_graph < 0.5 * drift_chain


def test_chain_sigma_adds_variances():
    local = _truth(65)
    e = _long_edges(local, 16, [0, 0, 0, 0.3, 0.4, 0.0], noise=0, rng=None)
    # 4 consecutive gap-16 edges cover 64 steps: sqrt(4 * 0.25) = 1.0
    assert abs(chain_sigma(e, 65, 16) - 1.0) < 1e-9
    assert np.isnan(chain_sigma(e, 65, 8))
    assert matrix_to_params(e.T).shape == (len(e.i), 6)
