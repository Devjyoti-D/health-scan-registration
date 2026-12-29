import numpy as np

from usrec.fusion import fuse, kalman_filter, measurement_noise, process_noise, rts_smoother


def _truth(T=600, seed=0):
    rng = np.random.default_rng(seed)
    return 0.35 + np.cumsum(rng.normal(0, 0.005, (T, 2)), 0)   # slowly varying velocity


def test_filter_and_smoother_beat_the_raw_measurement():
    x = _truth()
    rng = np.random.default_rng(1)
    z = x + rng.normal(0, 0.1, x.shape)
    Q, R = process_noise([x]), np.full(2, 0.01)
    xf, Pf, xp, Pp = kalman_filter([z], [R], Q)
    xs, _ = rts_smoother(xf, Pf, xp, Pp)
    raw, filt, sm = (np.abs(a - x)[50:].mean() for a in (z, xf, xs))
    assert filt < raw and sm < filt


def test_fusing_two_sensors_beats_each_alone():
    x = _truth()
    rng = np.random.default_rng(2)
    za, zb = x + rng.normal(0, 0.1, x.shape), x + rng.normal(0, 0.15, x.shape)
    Q = process_noise([x])
    Ra, Rb = measurement_noise([za], [x]), measurement_noise([zb], [x])
    e = lambda m, R: np.abs(fuse(m, R, Q)[0] - x)[50:].mean()  # noqa: E731
    both, a_only, b_only = e([za, zb], [Ra, Rb]), e([za], [Ra]), e([zb], [Rb])
    assert both < a_only < b_only


def test_missing_measurements_are_skipped():
    x = _truth(200)
    z = x.copy()
    z[50:60] = np.nan
    xf, Pf, _, _ = kalman_filter([z], [np.full(2, 1e-4)], np.full(2, 1e-4))
    assert np.all(np.isfinite(xf)) and np.all(Pf[55] > Pf[45])   # uncertainty grows while blind


def test_noise_estimates():
    x = np.zeros((1000, 1))
    z = x + np.random.default_rng(3).normal(0, 0.2, x.shape)
    assert abs(measurement_noise([z], [x])[0] - 0.04) < 0.005
