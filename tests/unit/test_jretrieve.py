from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data_input
from data_input import jretrieve as jr


def test_stations_to_argv_group():
    assert jr._stations_to_argv({"group": "1,2"}) == [
        "-a",
        "stn_group_id,1,2",
    ]


def test_stations_to_argv_locations_from_string():
    assert jr._stations_to_argv({"locations": "ARO,KLO"}) == ["-i", "nat_abbr,ARO,KLO"]


def test_stations_to_argv_bbox_from_string():
    assert jr._stations_to_argv({"bbox": "45.8,47.8,5.9,10.5"}) == [
        "-l",
        "45.8,47.8,5.9,10.5",
    ]


def test_stations_to_argv_rejects_ambiguous():
    with pytest.raises(ValueError, match="exactly one"):
        jr._stations_to_argv({"group": "x", "bbox": "1,2,3,4"})


def test_parse_selection_default_group():
    assert jr.parse_selection("jretrievedwh:") == (
        {"group": "SwissMetNet"},
        "prod",
        "surface",
        40,
        None,
    )
    assert jr.parse_selection("jretrievedwh:SwissMetNet") == (
        {"group": "SwissMetNet"},
        "prod",
        "surface",
        40,
        None,
    )


def test_parse_selection_keyvalue_and_stage():
    assert jr.parse_selection("jretrievedwh:locations=ARO,KLO;stage=devt") == (
        {"locations": "ARO,KLO"},
        "devt",
        "surface",
        40,
        None,
    )


def test_parse_selection_bbox_and_use_limitation():
    assert jr.parse_selection(
        "jretrievedwh:bbox=45.7,48.0,5.8,10.8;use_limitation=20"
    ) == (
        {"bbox": "45.7,48.0,5.8,10.8"},
        "prod",
        "surface",
        20,
        None,
    )


def test_check_prerequisites_ok(monkeypatch, tmp_path):
    conf = tmp_path / ".jretrievedwh-conf.prod.py"
    conf.write_text("# conf\n")
    monkeypatch.setattr(jr.shutil, "which", lambda name: "/opt/bin/jretrievedwh.py")
    monkeypatch.setenv("OPR_HOME", str(tmp_path))
    monkeypatch.setenv("JRETRIEVE_CLIENT_ID", "dummy-id")
    monkeypatch.setenv("JRETRIEVE_CLIENT_SECRET", "dummy-secret")
    jr.check_prerequisites("prod")  # should not raise


def test_check_prerequisites_missing_binary(monkeypatch):
    monkeypatch.setattr(jr.shutil, "which", lambda name: None)
    monkeypatch.setattr(jr.os.path, "isfile", lambda p: False)
    monkeypatch.setenv("JRETRIEVE_CLIENT_ID", "dummy-id")
    monkeypatch.setenv("JRETRIEVE_CLIENT_SECRET", "dummy-secret")
    with pytest.raises(jr.JretrieveError, match=r"\$PATH"):
        jr.check_prerequisites("prod")


def test_check_prerequisites_aggregates_all_problems(monkeypatch):
    monkeypatch.setattr(jr.shutil, "which", lambda name: None)
    monkeypatch.setattr(jr.os.path, "isfile", lambda p: False)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setenv("JRETRIEVE_CLIENT_ID", "dummy-id")
    monkeypatch.setenv("JRETRIEVE_CLIENT_SECRET", "dummy-secret")
    with pytest.raises(jr.JretrieveError) as exc:
        jr.check_prerequisites("prod")
    msg = str(exc.value)
    assert (
        "$PATH" in msg and "conf file not found" in msg
    )  # both reported, not just the first


def test_check_credentials_ok_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JRETRIEVE_CLIENT_ID", "dummy-id")
    monkeypatch.setenv("JRETRIEVE_CLIENT_SECRET", "dummy-secret")
    assert jr._check_credentials(tmp_path) is None


def test_check_credentials_ok_from_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("JRETRIEVE_CLIENT_ID", raising=False)
    monkeypatch.delenv("JRETRIEVE_CLIENT_SECRET", raising=False)
    (tmp_path / ".env").write_text(
        "JRETRIEVE_CLIENT_ID=id-from-file\nJRETRIEVE_CLIENT_SECRET=secret-from-file\n"
    )
    assert jr._check_credentials(tmp_path) is None


def test_check_credentials_missing_both_no_dotenv(monkeypatch, tmp_path):
    monkeypatch.delenv("JRETRIEVE_CLIENT_ID", raising=False)
    monkeypatch.delenv("JRETRIEVE_CLIENT_SECRET", raising=False)
    msg = jr._check_credentials(tmp_path)
    assert msg is not None
    assert "JRETRIEVE_CLIENT_ID" in msg
    assert "JRETRIEVE_CLIENT_SECRET" in msg
    assert ".env file not found" in msg


def test_check_credentials_dotenv_exists_but_incomplete(monkeypatch, tmp_path):
    monkeypatch.delenv("JRETRIEVE_CLIENT_ID", raising=False)
    monkeypatch.delenv("JRETRIEVE_CLIENT_SECRET", raising=False)
    (tmp_path / ".env").write_text("JRETRIEVE_CLIENT_ID=id-from-file\n")
    msg = jr._check_credentials(tmp_path)
    assert msg is not None
    assert "JRETRIEVE_CLIENT_SECRET" in msg
    assert ".env file exists" in msg


def test_check_prerequisites_missing_credentials(monkeypatch):
    monkeypatch.setattr(jr.shutil, "which", lambda name: "/opt/bin/jretrievedwh.py")
    monkeypatch.setattr(Path, "is_file", lambda self: str(self).endswith(".prod.py"))
    monkeypatch.delenv("JRETRIEVE_CLIENT_ID", raising=False)
    monkeypatch.delenv("JRETRIEVE_CLIENT_SECRET", raising=False)
    with pytest.raises(jr.JretrieveError, match="JRETRIEVE_CLIENT"):
        jr.check_prerequisites("prod")


def _sample_meta():
    return pd.DataFrame(
        {
            "station": [2, 1, 1],
            "op_since": [19900101000000, 19800101000000, 19800101000000],
            "op_till": ["", "", ""],
            "parameter": ["tre200s0", "fkl010z0", "tre200s0"],
            "latitude": [47.48, 46.79, 46.79],
            "longitude": [8.54, 9.68, 9.68],
            "elev": [426.0, 1878.0, 1878.0],
            "stn_name": ["Zurich", "Arosa", "Arosa"],
            "nat_abbr": ["KLO", "ARO", "ARO"],
        }
    )


def test_station_catalog_from_meta_collapses_and_sorts():
    cat = jr.StationCatalog.from_meta(_sample_meta())
    assert cat.n == 2
    assert list(cat.nat_abbr) == ["ARO", "KLO"]  # sorted by nat_abbr
    assert list(cat.station_id) == [1, 2]
    np.testing.assert_allclose(cat.latitude, [46.79, 47.48])


def _meta_with_history():
    """Meta with historical relocations, mixing current (empty op_till) and
    retired (populated op_till) rows across several parameters.

    GEN  – retired 1892 wind row (alphabetically-first param) vs current 2012 rows.
    CDF  – only the precip sensor is current; the pressure sensor was retired.
    ZZZ  – no current row at all (all retired) -> must fall back to latest op_since.
    """
    return pd.DataFrame(
        {
            "station": [1, 1, 1, 2, 2, 3, 3],
            "op_since": [
                18920101000000,
                20120101000000,
                20120101000000,
                19700101000000,
                20200101000000,
                19500101000000,
                19900101000000,
            ],
            "op_till": [
                "19390101000000",
                "",
                "",
                "19710101000000",
                "",
                "19700101000000",
                "20000101000000",
            ],
            "parameter": [
                "fkl010z0",
                "fkl010z0",
                "tde200s0",
                "pp0qffs0",
                "rre006i0",
                "tre200s0",
                "tre200s0",
            ],
            "latitude": [45.9313, 45.9276, 45.9276, 47.10, 47.20, 40.0, 41.0],
            "longitude": [9.0198, 9.0179, 9.0179, 6.79, 6.80, 1.0, 2.0],
            "elev": [1701.0, 1600.0, 1600.0, 1060.0, 500.0, 100.0, 200.0],
            "stn_name": ["Gen", "Gen", "Gen", "Cdf", "Cdf", "Zzz", "Zzz"],
            "nat_abbr": ["GEN", "GEN", "GEN", "CDF", "CDF", "ZZZ", "ZZZ"],
        }
    )


def test_from_meta_prefers_current_priority_and_falls_back():
    cat = jr.StationCatalog.from_meta(_meta_with_history())
    coord = {
        a: (la, lo, el)
        for a, la, lo, el in zip(
            cat.nat_abbr, cat.latitude, cat.longitude, cat.elevation
        )
    }
    # GEN: retired 1892 wind row must NOT win; current 2012 location chosen.
    assert coord["GEN"] == pytest.approx((45.9276, 9.0179, 1600.0))
    # CDF: pressure sensor retired 1971; current precip sensor location wins.
    assert coord["CDF"] == pytest.approx((47.20, 6.80, 500.0))
    # ZZZ: no current row -> fall back to the most recent op_since (1990).
    assert coord["ZZZ"] == pytest.approx((41.0, 2.0, 200.0))


def test_load_obs_data_from_jretrieve(monkeypatch):
    meta = pd.DataFrame(
        {
            "station": [1, 2],
            "op_since": [19800101000000, 19900101000000],
            "op_till": ["", ""],
            "parameter": ["tre200s0", "tre200s0"],
            "latitude": [46.79, 47.48],
            "longitude": [9.68, 8.54],
            "elev": [1878.0, 426.0],
            "stn_name": ["Arosa", "Zurich"],
            "nat_abbr": ["ARO", "KLO"],
        }
    )
    data = pd.DataFrame(
        {
            "station": [1, 1],
            "termin": [20250115000000, 20250115010000],
            "tre200s0": [10.0, 11.0],  # degC
            "fkl010z0": [3.0, 4.0],  # m/s
            "dkl010z0": [0.0, 90.0],  # deg
        }
    )
    # Skip the live environment check so the test runs anywhere (incl. CI,
    # which has no jretrievedwh.py / $OPR_HOME).
    monkeypatch.setattr(jr, "check_prerequisites", lambda *a, **k: None)
    monkeypatch.setattr(jr, "fetch_meta", lambda **kw: meta)
    monkeypatch.setattr(jr, "fetch_data", lambda **kw: data)

    ds = data_input.load_obs_data_from_jretrieve(
        "jretrievedwh:locations=ARO,KLO",
        datetime(2025, 1, 15, 0, 0),
        [0, 1],
        ["T_2M", "U_10M", "V_10M"],
    )

    assert set(ds.dims) == {"time", "values"}
    assert list(ds["values"].values) == ["ARO"]  # KLO all-NaN -> dropped
    assert set(ds.data_vars) == {"T_2M", "U_10M", "V_10M"}
    np.testing.assert_allclose(ds["T_2M"].sel(values="ARO").values, [283.15, 284.15])
    # DD=0 -> U=0, V=-FF ; DD=90 -> U=-FF, V=0
    np.testing.assert_allclose(
        ds["U_10M"].sel(values="ARO").values, [0.0, -4.0], atol=1e-5
    )
    np.testing.assert_allclose(
        ds["V_10M"].sel(values="ARO").values, [-3.0, 0.0], atol=1e-5
    )
    np.testing.assert_allclose(ds["latitude"].values, [46.79])
    assert "elevation" in ds.coords
    np.testing.assert_allclose(ds["elevation"].values, [1878.0])


def test_load_truth_data_forwards_root(monkeypatch):
    seen = {}

    def fake_loader(root, reftime, steps, params, **kwargs):
        seen["root"] = root
        return "SENTINEL"

    monkeypatch.setattr(data_input, "load_obs_data_from_jretrieve", fake_loader)
    out = data_input.load_truth_data(
        Path("jretrievedwh:SwissMetNet"), datetime(2025, 1, 15), [0], ["T_2M"]
    )
    assert out == "SENTINEL"
    assert "jretrievedwh:SwissMetNet" in str(seen["root"])


def test_load_obs_relative_humidity_and_wet_bulb(monkeypatch):
    """RELHUM_2M is read (ure200s0); TW_2M is derived from T, TD and station pressure."""
    reftime = datetime(2025, 11, 1)
    times = np.array(["2025-11-01T00", "2025-11-01T01"], dtype="datetime64[ns]")
    stations = ["BER", "KLO"]
    fetched = {}

    def fake_fetch_data(*, params, **kwargs):
        fetched["params"] = params
        return None

    def fake_to_xarray(df, short_names, catalog):
        def var(value):
            return (("time", "values"), np.full((2, 2), value))

        return data_input.xr.Dataset(
            {
                "ure200s0": var(80.0),
                "tre200s0": var(10.0),  # degC
                "tde200s0": var(5.0),  # degC
                "prestas0": var(950.0),  # hPa
            },
            coords={"time": times, "values": stations},
        )

    monkeypatch.setattr(
        jr, "parse_selection", lambda root: (None, "prod", None, 40, None)
    )
    monkeypatch.setattr(jr, "check_prerequisites", lambda stage: None)
    monkeypatch.setattr(jr, "fetch_meta", lambda **kwargs: None)
    monkeypatch.setattr(
        jr.StationCatalog, "from_meta", classmethod(lambda cls, m: None)
    )
    monkeypatch.setattr(jr, "fetch_data", fake_fetch_data)
    monkeypatch.setattr(data_input, "_jretrieve_df_to_xarray", fake_to_xarray)

    out = data_input.load_obs_data_from_jretrieve(
        "jretrievedwh:SwissMetNet", reftime, [0, 1], ["RELHUM_2M", "TW_2M"]
    )

    assert set(fetched["params"]) == {"ure200s0", "tre200s0", "tde200s0", "prestas0"}
    assert set(out.data_vars) == {"RELHUM_2M", "TW_2M"}
    np.testing.assert_allclose(out["RELHUM_2M"], 80.0)
    expected = data_input.ekmt.wet_bulb_temperature_from_dewpoint(
        np.array([283.15]), np.array([278.15]), np.array([95000.0])
    )[0]
    np.testing.assert_allclose(out["TW_2M"], expected, rtol=1e-6)
    assert 278.15 < expected < 283.15


def test_load_obs_data_from_jretrieve_ten_minutes(monkeypatch):
    """With lead times in minutes, the 10-min observations are kept; hourly sums
    (TOT_PREC1) only have values at full hours."""
    meta = pd.DataFrame(
        {
            "station": [1],
            "op_since": [19800101000000],
            "op_till": [""],
            "parameter": ["tre200s0"],
            "latitude": [47.48],
            "longitude": [8.54],
            "elev": [426.0],
            "stn_name": ["Zurich"],
            "nat_abbr": ["KLO"],
        }
    )
    termins = [20240101030000 + 1000 * i for i in range(6)] + [20240101040000]
    data = pd.DataFrame(
        {
            "station": [1] * 7,
            "termin": termins,
            "tre200s0": [4.6, 4.4, 4.3, 4.3, 4.4, 4.4, 4.4],  # degC
            "rre150z0": [0.1, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0],  # mm in 10 min
            "rre150h0": [0.4, None, None, None, None, None, 0.8],  # mm in 1 h
        }
    )
    seen = {}

    def fake_fetch_data(**kw):
        seen.update(kw)
        return data

    monkeypatch.setattr(jr, "check_prerequisites", lambda *a, **k: None)
    monkeypatch.setattr(jr, "fetch_meta", lambda **kw: meta)
    monkeypatch.setattr(jr, "fetch_data", fake_fetch_data)

    ds = data_input.load_obs_data_from_jretrieve(
        "jretrievedwh:locations=KLO",
        datetime(2024, 1, 1, 3, 0),
        [10, 20, 30, 40, 50, 60],
        ["T_2M", "TOT_PREC10MIN", "TOT_PREC1"],
        step_unit="m",
    )

    assert seen["increment_minutes"] == 10
    assert seen["end"] == datetime(2024, 1, 1, 4, 10)
    expected_times = np.datetime64("2024-01-01T03:10") + np.arange(6) * np.timedelta64(
        10, "m"
    )
    np.testing.assert_array_equal(ds["time"].values, expected_times)
    np.testing.assert_allclose(
        ds["T_2M"].sel(values="KLO").values,
        np.array([4.4, 4.3, 4.3, 4.4, 4.4, 4.4]) + 273.15,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        ds["TOT_PREC10MIN"].sel(values="KLO").values, [0.5, 0.3, 0, 0, 0, 0]
    )
    np.testing.assert_allclose(
        ds["TOT_PREC1"].sel(values="KLO").values,
        [np.nan] * 5 + [0.8],
    )
