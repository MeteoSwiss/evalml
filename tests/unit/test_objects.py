import numpy as np
import pandas as pd
import pytest

from events.objects import compare, find_objects, matched, summarise

N = 60
VALID = np.ones((N, N), dtype=bool)


def _field(*boxes, value=10.0):
    """Zero field with rectangles (y0, y1, x0, x1) set to ``value``."""
    f = np.zeros((N, N))
    for y0, y1, x0, x1 in boxes:
        f[y0:y1, x0:x1] = value
    return f


def test_objects_are_8_connected_and_small_ones_dropped():
    f = _field((5, 10, 5, 10), (20, 21, 20, 22))  # 25 cells and a 2-cell speck
    f[10, 10] = 10.0  # diagonal neighbour of (9, 9): same object

    labels, tab = find_objects(f, VALID, threshold=5.0, min_size=4)

    assert len(tab) == 1 and labels.max() == 1
    assert tab["size"].iloc[0] == 26
    assert tab["max"].iloc[0] == 10.0


def test_threshold_and_valid_mask():
    f = _field((5, 10, 5, 10), value=4.0)
    f[30:35, 30:35] = 20.0
    valid = VALID.copy()
    valid[30:35, 30:33] = False  # part of the second object outside coverage

    _, tab = find_objects(f, valid, threshold=5.0)

    assert tab["size"].tolist() == [10]  # first is below threshold, second clipped


def test_matching_within_buffer():
    obs, _ = find_objects(_field((10, 15, 10, 15)), VALID, 5.0)
    near, _ = find_objects(_field((10, 15, 24, 29)), VALID, 5.0)  # 10 cells right
    far, _ = find_objects(_field((10, 15, 26, 31)), VALID, 5.0)  # 12 cells right

    assert matched(obs, near, buffer=10).tolist() == [True]
    assert matched(obs, far, buffer=10).tolist() == [False]
    assert matched(obs, np.zeros_like(obs), buffer=10).tolist() == [False]


def test_compare_counts_hits_misses_and_false_alarms():
    # truth: a big cell and a small one far away; model: the big cell slightly
    # displaced, plus a spurious cell where nothing was observed
    obs = _field((5, 25, 5, 25), (50, 53, 50, 53))
    fcst = _field((8, 28, 8, 28), (5, 8, 45, 48))

    obj = compare(obs, fcst, VALID, thresholds=[5.0], buffer=5)

    o, f = obj[obj.role == "obs"], obj[obj.role == "fcst"]
    assert sorted(zip(o["size"], o["matched"])) == [(9, False), (400, True)]
    assert sorted(zip(f["size"], f["matched"])) == [(9, False), (400, True)]


def test_summarise_pod_and_far_per_size_bin():
    obj = pd.DataFrame(
        {
            "role": ["obs", "obs", "obs", "fcst", "fcst"],
            "size": [5, 6, 300, 7, 400],
            "matched": [True, False, True, False, True],
            "source": "m",
        }
    )

    s = summarise(obj, by=["source"], size_bins=(4, 10, 1000)).set_index("size_bin")

    small, big = s.iloc[0], s.iloc[1]
    assert (small.n_obs, small.n_detected, small.pod) == (2, 1, 0.5)
    assert (small.n_fcst, small.n_false_alarm, small.far) == (1, 1, 1.0)
    assert (big.pod, big.far) == (1.0, 0.0)


def test_no_objects_anywhere():
    obj = compare(np.zeros((N, N)), np.zeros((N, N)), VALID, thresholds=[1.0])
    assert obj.empty
    s = summarise(obj.assign(source="m"), by=["source"])
    assert s["n_obs"].sum() == 0 and np.isnan(s["pod"]).all()


@pytest.mark.parametrize("value", [np.nan])
def test_nan_in_field_is_no_rain(value):
    f = _field((5, 10, 5, 10))
    f[7, 7] = value
    _, tab = find_objects(f, VALID, 5.0)
    assert tab["size"].tolist() == [24]
