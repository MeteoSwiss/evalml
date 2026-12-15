import numpy as np
import pandas as pd
import pytest

from events.false_alarms import (
    density,
    edge_distance,
    far_rates,
    nearest_any_rain,
    nearest_edge,
)

AREA = np.ones((200, 200), dtype=bool)
AREA[[0, -1], :] = False
AREA[:, [0, -1]] = False
EDGE = edge_distance(AREA)


def _sys(role, threshold, cy, cx, size=np.pi, lead_h=24, source="m", init="2024-07-01"):
    """One system; the default size gives a radius of 1."""
    return {
        "init": pd.Timestamp(init),
        "source": source,
        "model": source.split("/")[0],
        "role": role,
        "threshold": threshold,
        "lead_h": lead_h,
        "window_end": pd.Timestamp(init) + pd.Timedelta(hours=lead_h),
        "size": size,
        "cy": cy,
        "cx": cx,
    }


def test_edge_distance_is_zero_outside_and_grows_inwards():
    assert EDGE[0, 50] == 0
    assert EDGE[1, 50] == 1
    assert EDGE[100, 100] == 99


def test_nearest_edge_subtracts_both_radii_and_respects_the_time_window():
    a = (np.array([4]), np.array([0.0]), np.array([0.0]), np.array([2.0]))
    near = (np.array([4]), np.array([0.0]), np.array([10.0]), np.array([3.0]))
    late = (np.array([6]), np.array([0.0]), np.array([10.0]), np.array([3.0]))
    assert nearest_edge(*a, *near) == pytest.approx([5.0])
    assert nearest_edge(*a, *late) == [np.inf]
    assert nearest_edge(*a, *late, dt=2) == pytest.approx([5.0])


def test_model_system_with_no_observed_rain_near_it_is_made_up():
    obj = pd.DataFrame(
        [
            _sys("fcst", 5.0, 100, 100),  # observed rain 20 km away
            _sys("obs", 1.0, 100, 120),
            _sys("fcst", 5.0, 50, 50),  # observed rain far away
            _sys("obs", 5.0, 100, 120),  # no model rain >= 1 mm at all
        ]
    )
    fa = nearest_any_rain(obj, EDGE, thresholds=(5.0,))
    assert len(fa) == 3  # the 1 mm system is only the "any rain" reference
    made_up = fa[fa["role"] == "fcst"].set_index("cy")["d_any"]
    assert made_up[100] == pytest.approx(18.0)
    assert made_up[50] == pytest.approx(np.hypot(50, 70) - 2)
    assert np.isinf(fa.loc[fa["role"] == "obs", "d_any"].iloc[0])
    assert fa.loc[fa["cy"] == 50, "edge_km"].iloc[0] == 50


def test_far_rates_shares_per_distance_and_edge_rule():
    fa = pd.DataFrame(
        [
            {**_sys("fcst", 5.0, 100, 100), "d_any": 10.0, "edge_km": 99.0},
            {**_sys("fcst", 5.0, 100, 100), "d_any": 70.0, "edge_km": 99.0},
            {**_sys("fcst", 5.0, 5, 100), "d_any": 70.0, "edge_km": 5.0},
            {**_sys("obs", 5.0, 100, 100), "d_any": 0.0, "edge_km": 99.0},
        ]
    )
    r = far_rates(fa, distances=(25, 50))
    assert r.loc[("m", 5.0, 25), "far_fa"] == pytest.approx(0.5)
    assert r.loc[("m", 5.0, 50), "far_fa"] == pytest.approx(0.5)
    assert r.loc[("m", 5.0, 50), "far_fa_per_window"] == 1.0
    no_edge = far_rates(fa, distances=(50,), edge=False)
    assert no_edge.loc[("m", 5.0, 50), "far_fa"] == pytest.approx(2 / 3)


def test_far_rates_average_over_members():
    fa = pd.DataFrame(
        [
            {**_sys("fcst", 5.0, 100, 100, source="e/001"), "d_any": 99.0},
            {**_sys("fcst", 5.0, 100, 100, source="e/002"), "d_any": 0.0},
            {**_sys("fcst", 5.0, 100, 100, source="e/002"), "d_any": 0.0},
            {**_sys("obs", 5.0, 100, 100, source="e/001"), "d_any": 0.0},
            {**_sys("obs", 5.0, 100, 100, source="e/002"), "d_any": 0.0},
        ]
    ).assign(edge_km=99.0)
    r = far_rates(fa, distances=(50,))
    assert r.loc[("e", 5.0, 50), "far_fa"] == pytest.approx(0.5)  # mean of 1 and 0


def test_density_counts_centres_per_box_per_100_windows():
    s = pd.DataFrame({"cy": [1, 9, 15], "cx": [1, 2, 25]})
    d = density(s, n_windows=50, shape=(30, 30), cell=10)
    assert d.shape == (4, 4)
    assert d[0, 0] == 4.0
    assert d[1, 2] == 2.0
    assert d.sum() == 6.0
