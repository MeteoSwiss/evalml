import numpy as np
import pandas as pd
import pytest

from events.objects import (
    L_BINS,
    compare,
    fit_horizon,
    fit_power_law,
    find_objects,
    matched,
    member_agreement,
    pair_errors,
    pair_iou,
    pair_objects,
    scores,
    summarise,
)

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


def _centroids(*yx):
    return pd.DataFrame({"cy": [p[0] for p in yx], "cx": [p[1] for p in yx]})


def test_pairing_is_optimal_not_greedy():
    # Nearest-first would pair B-P (3) and leave A-Q (14): total 17.
    # The optimal pairing is A-P (5) + B-Q (6) = 11.
    obs = _centroids((10, 10), (10, 18))  # A, B
    fcst = _centroids((10, 15), (10, 24))  # P, Q

    pair_o, pair_f, dist_o = pair_objects(obs, fcst, max_dist=20)

    assert pair_o[0] == pair_f[0] and pair_o[1] == pair_f[1]
    np.testing.assert_allclose(dist_o, [5, 6])


def test_pairs_beyond_max_dist_are_dropped():
    pair_o, pair_f, dist_o = pair_objects(
        _centroids((10, 10)), _centroids((10, 35)), max_dist=20
    )
    assert pair_o.tolist() == [-1] and pair_f.tolist() == [-1]
    assert np.isnan(dist_o).all()


def test_one_big_model_object_detects_two_cells_leniently_but_pairs_once():
    obs = _field((10, 14, 10, 14), (10, 14, 30, 34))  # two cells 20 apart
    fcst = _field((8, 16, 8, 36))  # one band over both

    obj = compare(obs, fcst, VALID, thresholds=[5.0], buffer=10, max_dist=20)

    o = obj[obj.role == "obs"]
    assert o["matched"].tolist() == [True, True]  # lenient: both detected
    assert (o["pair_c"] >= 0).sum() == 1  # centroid 1:1: one hit, one miss
    s = scores(obj, pair_col="pair_c").iloc[0]
    assert (s.hits, s.misses, s.false_alarms) == (1, 1, 0)
    assert s.csi == pytest.approx(0.5) and s.bias == pytest.approx(0.5)
    # by overlap, a 16-cell cell inside a 224-cell band has IoU 0.07 < 0.1
    s_iou = scores(obj).iloc[0]
    assert (s_iou.hits, s_iou.misses, s_iou.false_alarms) == (0, 2, 1)


def test_pair_errors_give_model_over_observed_ratios():
    obs = _field((10, 15, 10, 15), value=10.0)  # 25 cells, 10 mm
    fcst = _field((11, 14, 12, 15), value=30.0)  # 9 cells, 30 mm, close by

    obj = compare(obs, fcst, VALID, thresholds=[5.0]).assign(source="m")
    err = pair_errors(obj, keys=["source"], pair_col="pair_c").iloc[0]

    assert err.ratio_size == pytest.approx(9 / 25)
    assert err.ratio_max == pytest.approx(3.0)
    assert err.ratio_total == pytest.approx(270 / 250)
    assert err.pair_dist < 2


def test_summarise_one_to_one_columns():
    obs = _field((10, 14, 10, 14), (10, 14, 30, 34))
    fcst = _field((8, 16, 8, 36))
    obj = compare(obs, fcst, VALID, thresholds=[5.0]).assign(source="m")

    s = summarise(obj, by=["source"], pair_col="pair_c")

    assert s["n_detected"].sum() == 2 and s["n_paired_obs"].sum() == 1
    assert s["n_unpaired_fcst"].sum() == 0


def test_iou_pairs_highest_overlap_first_and_stops_at_min_iou():
    obs = _field((10, 20, 10, 20), (40, 44, 40, 44))  # A (100 cells), B (16)
    fcst = _field((12, 22, 10, 20), (30, 34, 30, 34))  # P: A shifted by 2; Q: far
    lab_o, _ = find_objects(obs, VALID, 5.0)
    lab_f, _ = find_objects(fcst, VALID, 5.0)

    pair_o, pair_f, iou_o = pair_iou(lab_o, lab_f, min_iou=0.1)

    assert pair_o[0] >= 0 and pair_o[0] == pair_f[0]  # A-P: 80 / 120
    assert iou_o[0] == pytest.approx(80 / 120)
    assert pair_o[1] == -1 and pair_f[1] == -1  # B and Q do not overlap
    pair_o, _, _ = pair_iou(lab_o, lab_f, min_iou=0.7)
    assert (pair_o == -1).all()


def test_iou_each_object_used_once():
    # one model object overlapping two observed ones: only the better pair counts
    obs = _field((10, 20, 10, 20), (10, 20, 21, 24))  # 100 and 30 cells
    fcst = _field((10, 20, 10, 23))  # 130 cells: IoU 100/130 and 20/140
    lab_o, _ = find_objects(obs, VALID, 5.0)
    lab_f, _ = find_objects(fcst, VALID, 5.0)

    pair_o, pair_f, iou_o = pair_iou(lab_o, lab_f)

    assert pair_o.tolist() == [0, -1] and pair_f.tolist() == [0]
    assert iou_o[0] == pytest.approx(100 / 130)


def test_error_split_rain_is_area_plus_intensity():
    obs = _field((10, 20, 10, 20), value=10.0)  # 100 cells x 10 mm
    fcst = _field((10, 18, 10, 20), value=5.0)  # 80 cells x 5 mm, IoU 0.8

    obj = compare(obs, fcst, VALID, thresholds=[1.0]).assign(source="m")
    err = pair_errors(obj, keys=["source"]).iloc[0]

    assert err.pair_iou == pytest.approx(0.8)
    assert err.dln_area == pytest.approx(np.log(0.8))
    assert err.dln_intensity == pytest.approx(np.log(0.5))
    assert err.dln_rain == pytest.approx(err.dln_area + err.dln_intensity)
    assert err.obs_L == pytest.approx(10.0)


def test_summarise_by_length_scale():
    obj = compare(_field((10, 20, 10, 20)), _field((10, 20, 10, 20)), VALID, [1.0])
    s = summarise(obj.assign(source="m"), by=["source"], size_bins=L_BINS, size_col="L")
    row = s[s["n_obs"] > 0].iloc[0]
    assert str(row.size_bin) == "[8.0, 16.0)" and row.pod_1to1 == 1.0


def test_member_agreement_counts_members_per_observed_system():
    obs = _field((10, 20, 10, 20), (40, 44, 40, 44))  # A (L 10), B (L 4)
    hit_a = _field((11, 21, 10, 20))  # overlaps A only
    hit_both = _field((10, 20, 10, 20), (40, 44, 41, 45))
    parts = [
        compare(obs, f, VALID, [5.0]).assign(source=s, init=0)
        for s, f in [
            ("ens/001", hit_a),
            ("ens/002", hit_both),
            ("ens/003", np.zeros((N, N))),
            ("det", hit_a),
        ]
    ]
    obj = pd.concat(parts, ignore_index=True)

    agr = member_agreement(obj, keys=["init"]).set_index(["model", "obs_id"])

    assert agr.loc[("ens", 0), "n_hits"] == 2 and agr.loc[("ens", 0), "n_sources"] == 3
    assert agr.loc[("ens", 1), "n_hits"] == 1
    assert (
        agr.loc[("det", 0), "frac_hits"] == 1.0 and agr.loc[("det", 1), "n_hits"] == 0
    )
    assert agr.loc[("ens", 0), "L"] == pytest.approx(10.0)


def test_fit_horizon_recovers_e_folding_time_with_diurnal_levels():
    t = np.arange(6, 121, 6)
    hour = t % 24
    a = np.where(hour == 18, 0.8, 0.4)  # afternoons detect more
    p = a * np.exp(-t / 50.0)
    n = np.full(t.shape, 10**7)

    fit = fit_horizon(t, p * n, n, group=hour)

    assert fit["T"] == pytest.approx(50.0, rel=0.01)
    assert fit["intercepts"][18] == pytest.approx(0.8, rel=0.02)
    assert fit["intercepts"][6] == pytest.approx(0.4, rel=0.02)


def test_fit_horizon_no_decay_is_infinite():
    t = np.array([6, 12, 18, 24])
    fit = fit_horizon(t, [50, 51, 52, 53], [100] * 4)
    assert np.isinf(fit["T"])


def test_fit_power_law():
    L = np.array([20.0, 40, 80, 160])
    fit = fit_power_law(L, 0.1 * L**1.8)
    assert fit["alpha"] == pytest.approx(1.8) and fit["c"] == pytest.approx(0.1)


def test_coverage_credits_a_big_model_system_over_two_cells():
    obs = _field((10, 14, 10, 14), (10, 14, 30, 34))  # two cells, 16 cells each
    fcst = _field((8, 16, 8, 36))  # one band over both (224 cells)

    obj = compare(obs, fcst, VALID, thresholds=[5.0])

    o, f = obj[obj.role == "obs"], obj[obj.role == "fcst"]
    assert o["cover"].tolist() == [1.0, 1.0] and o["covered"].all()  # both found
    assert f["cover"].iloc[0] == pytest.approx(32 / 224)  # band mostly dry in truth
    assert not f["covered"].iloc[0]  # so it is a false alarm
    s = scores(obj, hit_col="covered").iloc[0]
    assert (s.hits, s.misses, s.false_alarms) == (2, 0, 1)


def test_coverage_needs_half_of_the_system():
    obs = _field((10, 20, 10, 20))  # 100 cells
    fcst_40 = _field((10, 14, 10, 20))  # covers 40 cells
    fcst_60 = _field((10, 16, 10, 20))  # covers 60 cells

    o40 = compare(obs, fcst_40, VALID, [5.0]).query("role == 'obs'")
    o60 = compare(obs, fcst_60, VALID, [5.0]).query("role == 'obs'")

    assert o40["cover"].iloc[0] == pytest.approx(0.4) and not o40["covered"].iloc[0]
    assert o60["cover"].iloc[0] == pytest.approx(0.6) and o60["covered"].iloc[0]
    assert (
        compare(obs, fcst_40, VALID, [5.0], min_cover=0.3)
        .query("role == 'obs'")["covered"]
        .iloc[0]
    )


def test_coverage_without_model_systems_is_zero():
    obj = compare(_field((10, 20, 10, 20)), np.zeros((N, N)), VALID, [5.0])
    assert obj["cover"].tolist() == [0.0] and not obj["covered"].any()


def test_summarise_and_agreement_with_coverage():
    obs = _field((10, 14, 10, 14), (10, 14, 30, 34))
    fcst = _field((8, 16, 8, 36))
    obj = compare(obs, fcst, VALID, [5.0]).assign(source="det", init=0)

    s = summarise(obj, hit_col="covered", size_bins=(0, np.inf))
    assert s["pod"].iloc[0] == 1.0 and s["far"].iloc[0] == 1.0
    agr = member_agreement(obj, keys=["init"], hit_col="covered")
    assert agr["n_hits"].tolist() == [1, 1]
