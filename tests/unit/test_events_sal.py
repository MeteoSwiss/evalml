import numpy as np
import pandas as pd
import pytest

from events.sal import components, domain_size, sal, summary, wet_windows

N = 40
AREA = np.ones((N, N), dtype=bool)
D = domain_size(AREA)


def _box(y0, x0, size=8, value=10.0):
    f = np.zeros((N, N))
    f[y0 : y0 + size, x0 : x0 + size] = value
    return f


def _sal(obs, mod, valid=AREA):
    return sal(components(obs, valid), components(mod, valid), D)


def test_domain_size_is_the_largest_distance_across_the_domain():
    assert D == pytest.approx(np.hypot(N - 1, N - 1))


def test_perfect_forecast_scores_zero():
    r = _sal(_box(10, 10), _box(10, 10))
    assert (r["S"], r["A"], r["L"]) == pytest.approx((0, 0, 0))


def test_twice_the_rain_in_the_same_place_is_amplitude_only():
    r = _sal(_box(10, 10), _box(10, 10, value=20.0))
    assert r["A"] == pytest.approx(2 / 3)
    assert r["S"] == pytest.approx(0)
    assert r["L"] == pytest.approx(0)


def test_shifted_rain_is_location_only():
    r = _sal(_box(10, 10), _box(10, 20))
    assert r["L1"] == pytest.approx(10 / D)
    assert r["L2"] == pytest.approx(0)
    assert r["S"] == pytest.approx(0)
    assert r["A"] == pytest.approx(0)


def test_widespread_flat_rain_has_positive_structure():
    obs = np.zeros((N, N))
    obs[18:22, 18:22] = 10.0
    obs[19:21, 19:21] = 40.0  # peaked
    r = _sal(obs, _box(14, 14, size=12, value=10.0 * 16 / 144 + 1))
    assert r["S"] > 0.5


def test_cells_outside_valid_are_ignored():
    valid = AREA.copy()
    valid[:, 30:] = False
    mod = _box(10, 10)
    mod[0:5, 32:38] = 50.0  # rain outside the domain
    r = _sal(_box(10, 10), mod, valid)
    assert (r["S"], r["A"], r["L"]) == pytest.approx((0, 0, 0))


def test_dry_model_gives_nan_structure_and_location():
    r = _sal(_box(10, 10), np.zeros((N, N)))
    assert r["A"] == pytest.approx(-2)
    assert np.isnan(r["S"]) and np.isnan(r["L"])
    assert r["mod_n_obj"] == 0


def test_summary_and_wet_windows():
    d = pd.DataFrame(
        {
            "model": ["a", "a", "b"],
            "S": [0.1, -0.5, 0.0],
            "A": [0.1, 0.1, 0.0],
            "L": [0.1, 0.1, 0.0],
            "obs_mean": [1.0, 1.0, 0.01],
            "mod_mean": [1.0, 1.0, 1.0],
        }
    )
    wet = wet_windows(d)
    assert wet["model"].tolist() == ["a", "a"]
    s = summary(wet)
    assert s.loc["a", "good"] == 0.5
    assert s.loc["a", "|S|"] == pytest.approx(0.3)
    assert s.loc["a", "windows"] == 2
