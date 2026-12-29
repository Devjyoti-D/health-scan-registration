import numpy as np

from usrec.cache import downsample


def test_downsample_is_block_mean():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (3, 8, 12), dtype=np.uint8)
    y = downsample(x, 2)
    assert y.shape == (3, 4, 6) and y.dtype == np.uint8
    ref = x.reshape(3, 4, 2, 6, 2).astype(float).mean(axis=(2, 4))
    assert np.abs(y.astype(float) - ref).max() <= 0.5


def test_downsample_factor_one_is_identity():
    x = np.arange(24, dtype=np.uint8).reshape(1, 4, 6)
    assert downsample(x, 1) is x
