import numpy as np
import pytest

from usrec.evaluate import TEST, TRAIN, VAL, evaluate_scan, split_of, zero_motion
from usrec.geometry import local_transforms, params_to_matrix

T_SCALE = np.diag([0.229, 0.221, 1.0, 1.0])
T_RIGID = params_to_matrix([0.3, -0.4, 1.2, -70.7, -80.6, -46.2])


def _track(n=40, rot=0.0):
    steps = params_to_matrix(np.tile([rot, 0, 0, 0.1, 0, 0.35], (n - 1, 1)))
    T = [params_to_matrix([0.2, 0.1, 0.0, 10, 20, -800])]
    for s in steps:
        T.append(T[-1] @ s)
    return np.stack(T)


def test_splits_are_disjoint_and_cover_the_released_subjects():
    assert not (set(TRAIN) & set(TEST)) and not (set(TRAIN) & set(VAL)) and not (set(TEST) & set(VAL))
    assert len(TRAIN) + len(TEST) == 50 and split_of("045") == "test" and split_of("051") == "val"


def test_ground_truth_local_transforms_score_zero():
    T = _track(rot=0.001)
    e = evaluate_scan(T, local_transforms(T, T_RIGID), T_SCALE, T_RIGID)
    assert e["GPE"] < 1e-8 and e["LPE"] < 1e-8 and e["final_drift"] < 1e-8


def test_zero_motion_drift_equals_scan_length_for_pure_translation():
    T = _track()
    e = evaluate_scan(T, zero_motion(len(T)), T_SCALE, T_RIGID)
    assert e["final_drift"] == pytest.approx(e["length_mm"], rel=0.02)
