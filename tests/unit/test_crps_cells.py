"""evalml.crps_cells: the 8-cell 2 % rule (board 1282/1287/1288)."""

import copy
import json
import subprocess
from datetime import datetime, timedelta

import numpy as np
import pytest
import xarray as xr

from evalml import crps_cells as cc
from evalml.crps_cells import CellsError

INITS = [(datetime(2025, 1, 1) + timedelta(hours=60 * k)).strftime("%Y%m%d%H%M") for k in range(33)]
IDENT = {"dates_sha256": "7" * 64, "inits": INITS, "truth": {"pin": "kenda-v1.0", "truth_label": "truth-2b83", "verif_hash": "028b"},
         "region_masks": {r: r[0] * 64 for r in cc.REGIONS}}
ID = {**IDENT, "run": "e/a", "members": 10, "seeds": {f"{m:03d}": m for m in range(1, 11)}, "env_sha256": "S" * 64, "ic": "kenda-zharm"}


def _data(shift=0.0, noise=0.0, seed=1, inits=INITS):
    g, h = np.random.default_rng(0), np.random.default_rng(seed)
    out = {}
    for r in cc.REGIONS:
        out[r] = {}
        for v in cc.VARS:
            base = 1 + g.random((len(inits), len(cc.LEADS)))
            per_init = 1 + shift + noise * h.standard_normal((len(inits), 1))
            out[r][v] = {"CRPS": base * per_init, "ENS_VAR": np.full(base.shape, 0.5), "MSE": np.ones(base.shape),
                         "rank_hist": np.ones((*base.shape, 11))}
    return out


B_ID = {**ID, "run": "f/b", "ic": "kenda-raw"}


def _table(b, b_id=None, n=2000):
    return cc.table(ID, _data(), {**B_ID, **(b_id or {})}, b, n_boot=n)


def _gate(res):
    return [r for r in res["cells"] if r["gate_input"]]


def test_identical_runs_are_zero_and_pass():
    res = _table(_data())
    assert res["verdict"] == "PASS" and len(_gate(res)) == 8 and {r["region"] for r in _gate(res)} == {"icon"}
    assert all(r["change_pct"] == pytest.approx(0) and r["ci90_pct"] == pytest.approx([0, 0]) for r in res["cells"])


@pytest.mark.parametrize("shift,verdict", [(0.05, "FAIL"), (0.03, "FAIL"), (0.01, "PASS"), (-0.05, "PASS")])
def test_tight_shifts(shift, verdict):
    res = _table(_data(shift, 0.001))
    assert res["verdict"] == verdict and len(res["failed_cells"]) == (8 if verdict == "FAIL" else 0)
    assert all(r["change_pct"] == pytest.approx(100 * shift, abs=0.1) for r in _gate(res))


def test_shift_of_3_pct_with_ci_across_zero_passes():
    b = _data()
    f = np.where(np.arange(33) % 2, 1.40, 0.70)[:, None]  # large paired scatter
    for r in cc.REGIONS:
        for v in cc.VARS:
            x = b[r][v]["CRPS"] * f
            b[r][v]["CRPS"] = x * 1.03 * b[r][v]["CRPS"].mean() / x.mean()
            for leads in cc.WINDOWS.values():
                sel = [cc.LEADS.index(h) for h in leads]
                ref = _data()[r][v]["CRPS"][:, sel]
                b[r][v]["CRPS"][:, sel] *= 1.03 * ref.mean() / b[r][v]["CRPS"][:, sel].mean()
    res = _table(b)
    assert all(r["change_pct"] == pytest.approx(3) and r["ci90_pct"][0] < 0 < r["ci90_pct"][1] for r in _gate(res))
    assert res["verdict"] == "PASS"


def test_two_dry_inits_do_not_flip_a_cell():
    ref, b = _data(), _data(0.01)
    for d, x in ((ref, 1e-6), (b, 1e-3)):  # per-init ratio 1000
        d["icon"]["TOT_PREC6"]["CRPS"][[4, 20]] = x
    r, x = (d["icon"]["TOT_PREC6"]["CRPS"] for d in (ref, b))
    assert (x.mean(axis=1) / r.mean(axis=1)).mean() > 50  # what a mean of ratios would have seen
    res = cc.table(ID, ref, B_ID, b, n_boot=2000)
    rows = [c for c in _gate(res) if c["var"] == "TOT_PREC6"]
    assert res["verdict"] == "PASS" and all(c["change_pct"] == pytest.approx(1, abs=0.05) for c in rows)
    assert res["bootstrap"]["estimator"] == "ratio_of_means" and "ratio_of_means" in cc.report(res)


def test_info_regions_never_enter_the_verdict():
    b = _data()
    for r in cc.INFO_REGIONS:
        for v in cc.VARS:
            b[r][v]["CRPS"] *= 1.5
    res = _table(b)
    info = [r for r in res["cells"] if not r["gate_input"]]
    assert res["verdict"] == "PASS" and len(info) == 16 and all(r["exceeds_limit_info"] and "fail" not in r for r in info)
    assert cc.report(res).count(" info ") == 16


@pytest.mark.parametrize("change,match", [
    ({"dates_sha256": "8" * 64}, "init-list sha256"), ({"members": 5}, "members"), ({"inits": INITS[:-1]}, "inits"),
    ({"seeds": {f"{m:03d}": m + 1 for m in range(1, 11)}}, "member seeds"), ({"env_sha256": "T" * 64}, "env sha256"),
    ({"truth": {**ID["truth"], "pin": "kenda-v2.0"}}, "truth pin"),
    ({"region_masks": {**ID["region_masks"], "icon": "x" * 64}}, "region-mask sha256"), ({"env_sha256": None}, "env sha256")])
def test_identity_mismatch_refuses(change, match):
    with pytest.raises(CellsError, match=f"not comparable: {match}"):
        _table(_data(), change)


def test_bootstrap_is_reproducible_paired_and_by_whole_weeks():
    b = _data(0.03, 0.05)
    one, two = _table(b), _table(b)
    assert one["cells"] == two["cells"] and one["bootstrap"]["rng_seed"] == cc.RNG_SEED
    assert cc.table(ID, _data(), B_ID, b, n_boot=2000, seed=1)["cells"] != one["cells"]
    ids = cc.block_ids(["202501010000", "202501071200", "202501080000", "202503270000"])
    assert ids.tolist() == [0, 0, 1, 12]
    w = cc.block_draws(ids, 500)
    assert (w[:, 0] == w[:, 1]).all() and set(np.unique(w)) <= {0, 1, 2, 3}


def test_ssr_and_outside_match_the_definitions():
    r = _table(_data())["cells"][0]
    assert r["ssr_ref"] == pytest.approx(np.sqrt(0.5 * 11 / 10)) and r["pct_outside_B"] == pytest.approx(200 / 11)


# --- reading runs ---
def _write_run(root, run, inits, leads=(0, *cc.LEADS), seed=0, members=10, nan=False, factor=1.0, ic="kenda-raw"):
    env = root / f"data/runs/{run.split('/')[0]}"
    env.mkdir(parents=True, exist_ok=True)
    (env / "env_record.json").write_text(json.dumps({"env_sha256": "S" * 64}))
    for k, init in enumerate(inits):
        d = root / f"data/runs/{run}/{init}"
        d.mkdir(parents=True)
        shape = (2, 1, len(leads), 3, 1)
        dims = ("source", "forecast_reference_time", "step", "region", "station_group")
        ds = xr.Dataset(coords={"source": [run, "truth-2b83"], "forecast_reference_time": [np.datetime64("2025-01-01", "ns")],
                                "step": np.array(leads) * np.timedelta64(3600 * 10**9, "ns"), "region": list(cc.REGIONS),
                                "station_group": ["all"]}, attrs={"n_members": members})
        for v in cc.VARS:
            for s in ("CRPS", "ENS_VAR", "MSE"):
                ds[f"{v}.{s}"] = (dims, np.full(shape, (k + 1.0) * factor))
            ds[f"{v}.rank_hist"] = ((*dims, "rank"), np.ones((*shape, members + 1)))
        if nan:
            ds["PMSL.CRPS"][0, 0, 3, 0, 0] = np.nan
        ds.to_netcdf(d / "verif_028b.nc")
        (d / "ic_label.json").write_text(json.dumps({"ic": ic}))
        (d / "inference_job.out").write_text("".join(f"[x] member {m:03d}: start on GPU 0 (seed {seed + m})\n" for m in range(1, members + 1)))


def test_load_run_and_main(tmp_path, monkeypatch, capsys):
    few = [INITS[0], INITS[5], INITS[9]]
    ident = {**IDENT, "inits": few}
    _write_run(tmp_path, "e/a", few, ic="kenda-zharm")
    _write_run(tmp_path, "f/b", few, factor=1.05)
    rid, data = cc.load_run(tmp_path, "e/a", ident)
    assert rid["seeds"]["003"] == 3 and rid["members"] == 10 and data["icon"]["T_2M"]["CRPS"][:, 0].tolist() == [1, 2, 3]
    (tmp_path / "c.yaml").write_text(f"locations: {{output_root: {tmp_path}}}\n")
    monkeypatch.setattr(cc, "experiment_identity", lambda cfg: copy.deepcopy(ident))
    monkeypatch.setattr(cc.gate, "evalml_commit", lambda: {"commit": "c" * 40, "dirty": False})
    monkeypatch.setattr(cc, "check_commit", lambda c: {**c, "remote_branch": "x"})
    args = ["--config", str(tmp_path / "c.yaml"), "--ref", "e/a", "--B", "f/b", "--out", str(tmp_path / "o.json")]
    assert cc.main(args) == 0
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["verdict"] == "FAIL" and res["cells"][0]["change_pct"] == pytest.approx(5) and res["evalml"]["commit"]
    assert len(res["configs"]["B"]["sha256"]) == 64 and "FAIL: 8 of 8" in capsys.readouterr().out
    assert res["crps"] == "fair" and res["rule"].startswith("fair CRPS") and res["evalml"]["remote_branch"] == "x"
    assert cc.main(args) == 3 and "exists" in capsys.readouterr().err  # never overwritten
    swapped = [*args[:2], "--ref", "f/b", "--B", "e/a", "--out", str(tmp_path / "p.json")]
    assert cc.main(swapped) == 3 and "swapped" in capsys.readouterr().err and not (tmp_path / "p.json").exists()


@pytest.mark.parametrize("kw,match", [({"leads": (0, *cc.LEADS[:-1])}, r"leads \[72\] missing"), ({"nan": True}, "not finite")])
def test_incomplete_run_refuses(tmp_path, kw, match):
    _write_run(tmp_path, "e/a", INITS[:2], **kw)
    with pytest.raises(CellsError, match=match):
        cc.load_run(tmp_path, "e/a", {**IDENT, "inits": INITS[:2]})


def test_missing_init_refuses(tmp_path):
    _write_run(tmp_path, "e/a", INITS[:2])
    with pytest.raises(CellsError, match=f"init {INITS[2]}: verif_028b.nc missing"):
        cc.load_run(tmp_path, "e/a", {**IDENT, "inits": INITS[:3]})


def test_unpinned_dates_refuse():
    with pytest.raises(CellsError, match="not a pinned list"):
        cc.experiment_identity({"dates": ["2025-01-01T00:00"]})


@pytest.mark.parametrize("ref_ic,b_ic", [("kenda-raw", "kenda-zharm"), ("kenda-zharm", "kenda-zharm"), ("kenda-raw", "kenda-raw"), (None, "kenda-raw")])
def test_wrong_ic_for_a_role_refuses(ref_ic, b_ic):
    with pytest.raises(CellsError, match="do not match the roles"):
        cc.table({**ID, "ic": ref_ic}, _data(), {**B_ID, "ic": b_ic}, _data(), n_boot=10)


def test_dirty_unpushed_or_unreachable_commit_refuses(tmp_path):
    def git(*a, cwd=tmp_path / "w"):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    (tmp_path / "w").mkdir()
    git("init", "-q", "--bare", str(tmp_path / "r.git"), cwd=tmp_path)
    git("init", "-q")
    remote = str(tmp_path / "r.git")
    git("commit", "-q", "--allow-empty", "-m", "one")
    one = {"commit": git("rev-parse", "HEAD"), "dirty": False}
    git("push", "-q", remote, "HEAD:refs/heads/other")
    with pytest.raises(CellsError, match="no such branch"):
        cc.check_commit(one, tmp_path / "w", remote)
    git("push", "-q", remote, f"HEAD:refs/heads/{cc.BRANCH}")
    git("commit", "-q", "--allow-empty", "-m", "two")
    two = {"commit": git("rev-parse", "HEAD"), "dirty": False}
    w = tmp_path / "w"
    git("push", "-q", remote, "HEAD:refs/heads/other")  # pushed, but not on our branch
    assert cc.check_commit(one, w, remote)["remote_tip"] == one["commit"]
    for commit, rem, match in ((two, remote, "is not on crps-improve/eval-harness"), ({**one, "dirty": True}, remote, "dirty"),
                               ({"commit": "", "dirty": False}, remote, "unknown"), (one, str(tmp_path / "none"), "cannot read")):
        with pytest.raises(CellsError, match=match):
            cc.check_commit(commit, w, rem)
    git("push", "-q", remote, f"HEAD:refs/heads/{cc.BRANCH}")  # an ancestor of the pushed tip counts as pushed
    assert cc.check_commit(one, w, remote)["remote_tip"] == two["commit"]


def test_verif_crps_is_the_fair_estimator():
    import inspect

    import verification

    src = inspect.getsource(verification.verify_ensemble)
    assert src.count("crps_for_ensemble(") == 1 and 'method="fair"' in src and cc.CRPS_KIND == "fair"
