"""evalml.tripwire779 on synthetic protocol_val files (board 1347-1387)."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from evalml import tripwire779 as tw
from evalml.tripwire779 import EXIT, main

N, G = 356, 4  # as 4 nodes: 4 groups x 89 samples x 4 ranks


@pytest.fixture(autouse=True)
def pushed(monkeypatch):
    import evalml.crps_cells as cc

    monkeypatch.setattr(cc, "check_commit", lambda c: {**c, "remote_branch": "x"})


def test_dirty_or_unpushed_commit_refuses(tmp_path, monkeypatch, capsys):
    import evalml.crps_cells as cc

    def refuse(c):
        raise cc.CellsError("evalml tree dirty")

    monkeypatch.setattr(cc, "check_commit", refuse)
    rc, r = _run(tmp_path, _base() * NOISE)
    assert rc == EXIT["REFUSED"] and r is None and "dirty" in capsys.readouterr().err


def _base(sd=0.0):
    day = np.random.default_rng(3).standard_normal(N // 4 + 1)
    return 0.1356 * (1 + sd * day[np.arange(N) // 4]) * (1 + 1e-4 * np.random.default_rng(0).standard_normal(N))


def _write(d, tag, job, loss, edit=None, skip=()):
    d.mkdir(exist_ok=True)
    per = N // G
    for rank in range(4 * G):
        g = rank // 4
        rows = [{"batch_idx": k, "loss": float(loss[i]), "dataset_index": 1000 + i,
                 "t0": (datetime(2025, 1, 1) + timedelta(hours=6 * i)).isoformat()} for k, i in enumerate(range(g * per, (g + 1) * per))]
        rec = {"tag": tag, "job": job, "rank": rank, "group": g, "n_groups": G, "global_step": 0, "seed": 20250101,
               "n": per, "n_expected": per, "rows": rows}
        if edit:
            edit(rec)
        if rank not in skip:
            (d / f"protocol_val_{tag}_{job}_rank{rank}.json").write_text(json.dumps(rec))


def _run(tmp_path, l1, l0=None, path=None, **kw):
    d = tmp_path / "pv"
    _write(d, "step0", "11", _base() if l0 is None else l0)
    if l1 is not None:
        _write(d, "step1000", "22", l1, **kw)
    out = tmp_path / "o.json"
    args = ["--dir", str(d), "--step0-job", "11", "--step1000-job", "22", "--out", str(out)]
    rc = main(args + (["--path-check-job", path] if path else []))
    return rc, json.loads(out.read_text()) if out.exists() else None


NOISE = 1 + 1e-5 * np.random.default_rng(9).standard_normal(N)


@pytest.mark.parametrize("factor,status", [(1.0, "CLEAR"), (1.015, "CLEAR"), (1.03, "TRIGGERED"), (0.9, "CLEAR")])
def test_threshold(tmp_path, capsys, factor, status):
    rc, r = _run(tmp_path, _base() * factor * NOISE)
    out = capsys.readouterr().out
    assert rc == EXIT[status] and r["status"] == status and r["margin_pct"] == pytest.approx(2)
    assert f"TRIPWIRE: {status}" in out and out.index("SANITY: OK") < out.index("TRIPWIRE:")
    assert r["step0"]["n"] == N and r["step0"]["sample_ids_sha256"] == r["step1000"]["sample_ids_sha256"] and r["evalml"]["commit"]


def test_identical_values_are_clear_as_a_statistic():
    x = _base()
    assert tw.verdict(x, x, [str(i // 4) for i in range(N)])["status"] == "CLEAR"


def test_large_se_raises_the_margin(tmp_path):
    x = _base(sd=0.25)
    rc, r = _run(tmp_path, x * 1.03 * NOISE, l0=x)
    assert r["two_SE_pct"] > 3 and r["margin_pct"] == r["two_SE_pct"] and (rc, r["status"]) == (0, "CLEAR")


def test_se_is_day_blocked_and_reproducible():
    x, days = _base(sd=0.1), [str(i // 4) for i in range(N)]
    se, n = tw.day_block_se(x, days)
    assert (se, n) == tw.day_block_se(x, days) and n == 89
    assert se == pytest.approx(x.reshape(89, 4).mean(axis=1).std() / np.sqrt(89), rel=0.05)  # not std/sqrt(356)
    assert se != tw.day_block_se(x, days, seed=1)[0]


@pytest.mark.parametrize("l1,why", [(_base() * 2.1, "ratio"), (_base() * 0.4, "ratio"), (_base(), "bit-identical")])
def test_sanity_stops_without_a_verdict(tmp_path, capsys, l1, why):
    rc, r = _run(tmp_path, l1)
    out = capsys.readouterr().out
    assert rc == EXIT["STOP-AND-LOOK"] and why in r["reason"] and "L1" not in r
    assert "SANITY: STOP-AND-LOOK" in out and "TRIPWIRE" not in out and "p95=" in out


def _cut(rec):
    rec["rows"] = rec["rows"][:-1]


@pytest.mark.parametrize("l1,kw", [(None, {}), (_base() * NOISE, {"skip": (7,)}), (_base() * NOISE, {"skip": (12, 13, 14, 15)}),
                                   (_base() * NOISE, {"skip": (15,)}), (_base() * NOISE, {"edit": _cut})])
def test_missing_or_partial_step1000_is_not_evaluated(tmp_path, capsys, l1, kw):
    rc, r = _run(tmp_path, l1, **kw)
    assert rc == EXIT["NOT_EVALUATED"] != 0 and r["status"] == "NOT_EVALUATED" and "NOT_EVALUATED" in capsys.readouterr().out


def test_unreadable_step1000_is_not_evaluated(tmp_path):
    _write(tmp_path / "pv", "step1000", "22", _base() * NOISE)
    (tmp_path / "pv/protocol_val_step1000_22_rank3.json").write_text('{"tag": "step1000", "rows": [')
    assert _run(tmp_path, None)[0] == EXIT["NOT_EVALUATED"]


def _ids(rec):
    rec["rows"][0]["dataset_index"] = 5


def _date(rec):
    rec["rows"][0]["t0"] = "2025-06-01T00:00:00"


def _seed(rec):
    rec["seed"] = 1


def _groups(rec):
    rec["group"] = (rec["group"] + 1) % G


def _rank_loss(rec):
    if rec["rank"] == 5:
        rec["rows"][2]["loss"] *= 1 + 1e-9


def _nan(rec):
    rec["rows"][2]["loss"] = float("nan")


def _n_groups(rec):
    rec["group"], rec["n_groups"] = rec["rank"] // 2, 8


def _half_n_groups(rec):
    rec["n_groups"] = 4 if rec["rank"] else 5


@pytest.mark.parametrize("edit,match", [(_ids, "differ in"), (_date, "differ in"), (_seed, "seeds"), (_groups, "group"),
                                        (_rank_loss, "disagree"), (_nan, "non-finite"), (_n_groups, "more than one group"),
                                        (_half_n_groups, "disagree on n_groups")])
def test_mismatches_refuse(tmp_path, capsys, edit, match):
    rc, r = _run(tmp_path, _base() * NOISE, edit=edit)
    assert rc == EXIT["REFUSED"] and r is None and match in capsys.readouterr().err


def test_a_different_n_groups_alone_refuses():
    a = {"tag": "step0", "ids": [1], "group": [0], "seeds": {0: 1}, "ranks": {0: [0]}, "n_groups": 4, "sample_ids_sha256": "a" * 64}
    with pytest.raises(tw.TripwireError, match="n_groups"):
        tw.check_same(a, {**a, "n_groups": 1})


@pytest.mark.parametrize("tag", ["step0", "step1000"])
def test_files_of_another_job_refuse(tmp_path, capsys, tag):
    _write(tmp_path / "pv", tag, "33", _base())
    rc, r = _run(tmp_path, _base() * NOISE)
    assert rc == EXIT["REFUSED"] and r is None and "other jobs ['33']" in capsys.readouterr().err


def test_missing_step0_refuses_and_output_is_never_overwritten(tmp_path):
    _write(tmp_path / "pv", "step1000", "22", _base())
    args = ["--dir", str(tmp_path / "pv"), "--step0-job", "11", "--step1000-job", "22", "--out", str(tmp_path / "o.json")]
    assert main(args) == EXIT["REFUSED"] and not (tmp_path / "o.json").exists()
    (tmp_path / "o.json").write_text("x")
    assert main(args) == EXIT["REFUSED"] and (tmp_path / "o.json").read_text() == "x"
    assert main(["--dir", "x"]) == EXIT["REFUSED"]


@pytest.mark.parametrize("scale,result", [(1 + 5e-7, "PATH_EQUIVALENT"), (1 + 1e-4, "PATH_DIFFERS")])
def test_path_check_on_triggered(tmp_path, capsys, scale, result):
    _write(tmp_path / "pv", "step0v", "44", _base() * scale)  # its files never count as step0
    rc, r = _run(tmp_path, _base() * 1.03, path="44")
    assert rc == EXIT["TRIGGERED"] and r["path_check"]["result"] == result and f"PATH CHECK: {result}" in capsys.readouterr().out


def test_path_check_only_on_triggered_and_never_hides_it(tmp_path):
    _write(tmp_path / "pv", "step0v", "44", _base())
    assert "path_check" not in _run(tmp_path, _base() * NOISE, path="44")[1]
    (tmp_path / "o.json").unlink()
    rc, r = _run(tmp_path, _base() * 1.03, path="45")
    assert rc == EXIT["TRIGGERED"] and r["path_check"]["result"] == "NOT_EVALUATED"


def test_exit_codes_are_distinct():
    assert len(set(EXIT.values())) == len(EXIT) and [k for k, v in EXIT.items() if v == 0] == ["CLEAR"]
