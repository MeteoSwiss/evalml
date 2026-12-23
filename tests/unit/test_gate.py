"""evalml.gate: four-role tripwire (1155/1157), freeze/reuse, guards (a)-(c)."""

import json

import pytest

from evalml import gate
from evalml.gate import GateError

INITS = ["202501030000", "202501111200", "202501200000", "202501281200"]
RUNS = {"realch1": "e/73df", "raw": "e/364c", "zharm": "e/c7a3", "B": "f/364c"}
BIAS = {"realch1": [0.0, -0.1, 0.1, 0.0], "raw": [1.3, 1.0, 1.5, 1.1], "zharm": [0.1, 0.0, 0.2, -0.1],
        "B": [0.4, 0.2, 0.6, 0.3]}
TID = {"truth_label": "truth-2b83", "verif_hash": "028b", "realpath": "/k.zarr", "pin": "kenda-v1.0", "uuid": "u",
       "zattrs_sha256": "z"}
MASK = {"name": "alpennordhang", "sha256": "m" * 64, "n_nodes": 100, "n_grid": 1000, "shapefile_sha256": {}}
CLEAN = {"commit": "c" * 40, "dirty": False}


def _rows(roles=gate.ROLES, env=None, drop=None, plugin="p" * 64, bias=None, members=5):
    env, bias = env or {}, bias or BIAS
    rows = []
    for role in roles:
        for k, init in enumerate(INITS):
            for h in (0, 24, 30, 36, 42, 48, 54):
                if drop and (role, init) == drop:
                    continue
                rows.append({"role": role, "source_id": RUNS[role], "env_sha256": env.get(role, "S" * 64),
                             "ic": {"zharm": "kenda-zharm", "realch1": "reach1"}.get(role, "kenda-raw"),
                             "plugin_sha256": plugin if role == "zharm" else None, "init": init, "lead_h": h,
                             "region": "alpennordhang", "param": "T_2M", "n_members": members,
                             "bias": bias[role][k] + (0.0 if 24 <= h <= 48 else 9.0)})
    return rows


def _d(a, b, bias=BIAS):
    return sum(x - y for x, y in zip(bias[a], bias[b])) / len(INITS)


def test_formula_live_four_roles():
    res = gate.tripwire(_rows())
    den, ref, brow = _d("raw", "realch1"), _d("zharm", "realch1"), _d("B", "zharm")
    assert res["D_K"][0] == pytest.approx(den) and res["ref_K"][0] == pytest.approx(ref)
    assert res["B_row_K"][0] == pytest.approx(brow) and res["df"] == 3
    assert res["pct_of_D"][0] == pytest.approx(100 * brow / den)
    assert res["pct_of_D"][1] == pytest.approx(100 * res["B_row_K"][1] / den)  # CI scaled by the same D
    assert res["raw_minus_zharm_K"][0] == pytest.approx(_d("raw", "zharm"))
    assert res["B_minus_realch1_K"][0] == pytest.approx(_d("B", "realch1"))
    assert res["info"] == [] and res["env_sha256"] == "S" * 64 and res["plugin_sha256"] == "p" * 64


def test_overshoot_info_not_refusal(capsys):
    cold = {**BIAS, "B": [z - 0.6 for z in BIAS["zharm"]]}
    res = gate.tripwire(_rows(bias=cold))
    assert res["pct_of_D"][0] < -25 and res["info"] == ["INFO: overshoot to cold (< -25 %)"]
    assert "INFO: overshoot to cold (< -25 %)" in gate.report(res)


@pytest.mark.parametrize("kw,match", [
    ({"env": {"B": "T" * 64}}, "env sha256 differs between roles"),
    ({"drop": ("B", INITS[2])}, "inits differ"),
    ({"plugin": None}, "without plugin sha256"),
    ({"members": 4}, "without 5 members"),
])
def test_live_refusals(kw, match):
    with pytest.raises(GateError, match=match):
        gate.tripwire(_rows(**kw))


def test_refuses_missing_lead_and_two_runs():
    rows = [r for r in _rows() if not (r["role"] == "raw" and r["init"] == INITS[0] and r["lead_h"] == 36)]
    with pytest.raises(GateError, match="missing"):
        gate.tripwire(rows)
    rows = _rows()
    rows[0] = {**rows[0], "source_id": "other/73df"}
    with pytest.raises(GateError, match="exactly one run"):
        gate.tripwire(rows)


def _freeze(tmp_path, bias=BIAS, commit=CLEAN):
    rows = _rows(gate.BASE_ROLES, bias=bias)
    x = gate.per_init_x(rows, gate.BASE_ROLES)
    return gate.freeze(x, gate.check_identity(rows, gate.BASE_ROLES), TID, MASK, tmp_path / "gate_frozen.json", commit)


def test_freeze_then_b_reuses_frozen_d(tmp_path):
    rec = _freeze(tmp_path)
    f = tmp_path / "gate_frozen.json"
    assert (tmp_path / "gate_frozen.json.sha256").read_text().split()[0] == rec["file_sha256"]
    on_disk = json.loads(f.read_text())
    assert on_disk["D_K"][0] == pytest.approx(_d("raw", "realch1")) and on_disk["inits"] == INITS
    assert on_disk["region_mask"]["sha256"] == "m" * 64 and on_disk["truth"]["pin"] == "kenda-v1.0"
    assert on_disk["evalml"]["commit"] == "c" * 40 and on_disk["runs"]["zharm"] == "e/c7a3"
    res = gate.evaluate_b(_rows(("B",)), gate.load_frozen(f), TID, MASK)
    assert res["B_row_K"][0] == pytest.approx(_d("B", "zharm"))
    assert res["pct_of_D"][0] == pytest.approx(100 * _d("B", "zharm") / _d("raw", "realch1"))
    assert res["frozen_sha256"] == rec["file_sha256"] and res["df"] == 3


@pytest.mark.parametrize("bias,match", [
    ({**BIAS, "raw": [r - 0.05 for r in BIAS["realch1"]]}, "<= 0"),               # (a) D <= 0
    ({**BIAS, "raw": [r + d for r, d in zip(BIAS["realch1"], [1.0, -0.9, 0.8, -0.7])]}, "includes 0"),  # (a) CI
])
def test_freeze_refuses_bad_denominator(tmp_path, bias, match):
    with pytest.raises(GateError, match=match):
        _freeze(tmp_path, bias=bias)
    assert not (tmp_path / "gate_frozen.json").exists()


def test_freeze_refuses_dirty_tree_and_overwrite(tmp_path):
    with pytest.raises(GateError, match="dirty"):
        _freeze(tmp_path, commit={"commit": "c" * 40, "dirty": True})
    _freeze(tmp_path)
    with pytest.raises(GateError, match="never overwritten"):
        _freeze(tmp_path)


def test_b_refusals_against_frozen(tmp_path):
    _freeze(tmp_path)
    f = tmp_path / "gate_frozen.json"
    frozen = gate.load_frozen(f)
    with pytest.raises(GateError, match="env_sha256"):
        gate.evaluate_b(_rows(("B",), env={"B": "T" * 64}), frozen, TID, MASK)
    with pytest.raises(GateError, match="inits differ.*required"):
        gate.evaluate_b([r for r in _rows(("B",)) if r["init"] != INITS[1]], frozen, TID, MASK)
    with pytest.raises(GateError, match="region_mask"):                             # (b) mask
        gate.evaluate_b(_rows(("B",)), frozen, TID, {**MASK, "sha256": "n" * 64})
    with pytest.raises(GateError, match="truth"):                                   # (b) truth pin
        gate.evaluate_b(_rows(("B",)), frozen, {**TID, "verif_hash": "ffff"}, MASK)
    with pytest.raises(GateError, match="without 5 members"):
        gate.evaluate_b(_rows(("B",), members=3), frozen, TID, MASK)
    f.write_text(f.read_text().replace('"n_inits": 4', '"n_inits": 5'))              # edited after freezing
    with pytest.raises(GateError, match="edited after freezing"):
        gate.load_frozen(f)


@pytest.mark.parametrize("key,value", [("pin", "kenda-v2.0"), ("uuid", "other"), ("zattrs_sha256", "other"),
                                       ("realpath", "/other.zarr"), ("truth_label", "truth-ffff")])
def test_b_refuses_truth_pin_mismatch(tmp_path, key, value):
    _freeze(tmp_path)
    with pytest.raises(GateError, match="differs from the frozen record: truth"):
        gate.evaluate_b(_rows(("B",)), gate.load_frozen(tmp_path / "gate_frozen.json"), {**TID, key: value}, MASK)


@pytest.mark.parametrize("key,value", [("leads_h", [24, 30, 36, 42]), ("members", 3), ("region", "icon"),
                                       ("param", "TD_2M"), ("level", 0.95), ("formula", "other")])
def test_b_refuses_record_made_with_other_settings(tmp_path, key, value):
    _freeze(tmp_path)
    frozen = {**gate.load_frozen(tmp_path / "gate_frozen.json"), key: value}
    with pytest.raises(GateError, match=f"differs from the frozen record: {key}"):
        gate.evaluate_b(_rows(("B",)), frozen, TID, MASK)


def test_b_refuses_missing_lead_against_frozen(tmp_path):
    _freeze(tmp_path)
    rows = [r for r in _rows(("B",)) if not (r["init"] == INITS[0] and r["lead_h"] == 48)]
    with pytest.raises(GateError, match="missing .role, init, lead."):
        gate.evaluate_b(rows, gate.load_frozen(tmp_path / "gate_frozen.json"), TID, MASK)


def _main_b(tmp_path, monkeypatch, bias, mask=MASK):
    """gate.main for a B call against a frozen record; only the file readers are replaced."""
    _freeze(tmp_path)
    (tmp_path / "cfg.yaml").write_text("truth: {root: /k.zarr}\nlocations: {output_root: out}\n")
    monkeypatch.setattr(gate, "truth_identity", lambda cfg: TID)
    monkeypatch.setattr(gate, "region_spec", lambda cfg: {})
    monkeypatch.setattr(gate, "region_mask", lambda spec, root: mask)
    monkeypatch.setattr(gate, "rows_from_runs", lambda out, runs, tid: _rows(tuple(runs), bias=bias))
    return gate.main(["--config", str(tmp_path / "cfg.yaml"), "--frozen", str(tmp_path / "gate_frozen.json"),
                      "--B", RUNS["B"]])


def test_main_overshoot_prints_info_and_returns_0(tmp_path, monkeypatch, capsys):
    cold = {**BIAS, "B": [z - 0.6 for z in BIAS["zharm"]]}
    assert _main_b(tmp_path, monkeypatch, cold) == 0
    assert "INFO: overshoot to cold (< -25 %)" in capsys.readouterr().out


def test_main_frozen_mismatch_returns_3(tmp_path, monkeypatch, capsys):
    assert _main_b(tmp_path, monkeypatch, BIAS, mask={**MASK, "sha256": "n" * 64}) == 3
    assert "REFUSED: differs from the frozen record: region_mask" in capsys.readouterr().err


def test_truth_identity_reproduces_common_smk_hashes(monkeypatch):
    import evalml.dataset_pins as dp

    monkeypatch.setattr(dp, "fingerprint", lambda p: {"realpath": p, "uuid": "u", "zattrs_sha256": "z"})
    monkeypatch.setattr(dp, "check_pin", lambda fp, pins: {"name": "kenda-v1.0"})
    monkeypatch.setattr(dp, "load_pins", lambda: {})
    cfg = {"truth": {"label": "KENDA-CH1", "root": "/store_new/mch/msopr/ml/datasets/mch-ich1-1km-2024-2025-1h-pl13-v1.0.zarr"},
           "experiment": {}}
    tid = gate.truth_identity(cfg)
    assert (tid["truth_label"], tid["verif_hash"]) == ("truth-2b83", "028b")   # the gate config's existing outputs
    with pytest.raises(GateError, match="station_holdout"):
        gate.truth_identity({**cfg, "experiment": {"station_holdout": ["ABO"]}})


def test_role_ic_labels_and_explicit_inits(tmp_path):
    rows = _rows()
    with pytest.raises(GateError, match="ic label 'kenda-zharm\\(overlay\\)', need kenda-zharm"):
        gate.tripwire([{**r, "ic": "kenda-zharm(overlay)"} if r["role"] == "zharm" else r for r in rows])
    with pytest.raises(GateError, match="role raw .* need kenda-raw"):
        gate.tripwire([{**r, "ic": "reach1"} if r["role"] == "raw" else r for r in rows])
    # an extra init in two roles is ignored once inits are given; a required init missing is refused
    extra = [{**r, "init": "202503031200"} for r in rows if r["role"] in ("realch1", "raw") and r["init"] == INITS[0]]
    assert gate.tripwire(rows + extra, INITS)["n_inits"] == 4
    with pytest.raises(GateError, match="inits differ"):
        gate.tripwire(rows + extra)
    with pytest.raises(GateError, match="required"):
        gate.tripwire(rows, INITS + ["202503120000"])
    f = tmp_path / "inits.txt"
    f.write_text("# c\nforecaster-x-2a79/364c:202501030000\nforecaster-x-2a79/73df:202501030000\n202501111200\n")
    assert gate.parse_inits(f"@{f}") == ["202501030000", "202501111200"]
    with pytest.raises(GateError, match="YYYYmmddHHMM"):
        gate.parse_inits("2025-01-03T00")
