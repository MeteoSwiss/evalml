import json

import pytest

from diagnostics import melt_for_dashboard, parse_logs
from diagnostics import parse_gpu_metrics_log, parse_sacct_log

SACCT_CONTENT = """\
JobID|JobName|Elapsed|CPUTime|MaxRSS|MaxVMSize|AveRSS|MaxDiskRead|MaxDiskWrite
12345678|run_with_metrics.sh|00:05:23|02:08:48|0|0|0|4320K|2100K
12345678.0|run_with_metrics.sh|00:05:23|02:08:48|2048K|5120K|1024K|4320K|2100K
12345678.batch|batch|00:00:01|00:00:24|512K|1024K|256K|0|0
"""

DMON_CONTENT = """\
# gpu   Date        Time        Idx   sm   mem   enc   dec   pwr  mclk  pclk pviol tviol    fb  bar1 sbecc dbecc   pci gtemp mtemp
# Devicems                           %     %     %     %    W   MHz   MHz      %     % MiB   MiB                       C     C
20250602 12:34:56    0   85    70     0     0   250  1215  1530     0     0  8192 10240     0     0     0    65    50
20250602 12:35:01    0   90    75     0     0   260  1215  1530     0     0  8300 10240     0     0     0    66    51
"""


def test_parse_sacct_wall_time(tmp_path):
    log_file = tmp_path / "slurm_metrics.log"
    log_file.write_text(SACCT_CONTENT)

    result = parse_sacct_log(str(log_file))

    assert result["wall_time_s"] == pytest.approx(5 * 60 + 23)


def test_parse_sacct_max_rss(tmp_path):
    log_file = tmp_path / "slurm_metrics.log"
    log_file.write_text(SACCT_CONTENT)

    result = parse_sacct_log(str(log_file))

    # 2048K = 2.0 MB; 512K = 0.5 MB; parent row is 0 → max is 2.0
    assert result["max_rss_mb"] == pytest.approx(2.0, rel=1e-3)


def test_parse_sacct_missing_file(tmp_path):
    result = parse_sacct_log(str(tmp_path / "does_not_exist.log"))
    assert result == {}


def test_parse_sacct_empty_file(tmp_path):
    f = tmp_path / "slurm_metrics.log"
    f.write_text("")
    assert parse_sacct_log(str(f)) == {}


def test_parse_gpu_metrics_utilisation(tmp_path):
    log_file = tmp_path / "gpu_metrics.log"
    log_file.write_text(DMON_CONTENT)

    result = parse_gpu_metrics_log(str(log_file))

    assert result["gpu_util_mean"] == pytest.approx((85 + 90) / 2, rel=1e-3)
    assert result["gpu_util_max"] == pytest.approx(90.0)


def test_parse_gpu_metrics_memory(tmp_path):
    log_file = tmp_path / "gpu_metrics.log"
    log_file.write_text(DMON_CONTENT)

    result = parse_gpu_metrics_log(str(log_file))

    assert result["gpu_mem_used_mean"] == pytest.approx((8192 + 8300) / 2, rel=1e-3)
    assert result["gpu_mem_used_max"] == pytest.approx(8300.0)


def test_parse_gpu_metrics_power(tmp_path):
    log_file = tmp_path / "gpu_metrics.log"
    log_file.write_text(DMON_CONTENT)

    result = parse_gpu_metrics_log(str(log_file))

    assert result["gpu_power_mean"] == pytest.approx((250 + 260) / 2, rel=1e-3)


def test_parse_gpu_metrics_missing_file(tmp_path):
    assert parse_gpu_metrics_log(str(tmp_path / "does_not_exist.log")) == {}


def test_parse_logs_reads_slurm_and_gpu_files(tmp_path):
    workdir = tmp_path / "data" / "runs" / "forecaster-abc" / "202503010000"
    workdir.mkdir(parents=True)
    (workdir / "slurm_metrics.log").write_text(SACCT_CONTENT)
    (workdir / "gpu_metrics.log").write_text(DMON_CONTENT)
    (workdir / "slurm_job_id").write_text("12345678\n")

    records = parse_logs(
        run_info=[
            {
                "workdir": str(workdir),
                "run_id": "forecaster-abc",
                "init_time": "202503010000",
            }
        ],
        label_map={"forecaster-abc": "My Model"},
        gpu_map={"forecaster-abc": 2},
    )

    assert len(records) == 1
    r = records[0]
    assert r["source"] == "My Model"
    assert r["run_id"] == "forecaster-abc"
    assert r["model_type"] == "forecaster"
    assert r["init_time"] == "2025-03-01T00:00:00"
    assert r["n_gpu"] == 2
    assert r["job_id"] == "12345678"
    assert r["wall_time_s"] == pytest.approx(323.0)
    assert r["gpu_hours"] == pytest.approx(323.0 / 3600 * 2, rel=1e-3)
    assert "gpu_util_mean" in r
    assert "max_rss_mb" in r


def test_parse_logs_missing_workdir_is_skipped(tmp_path):
    records = parse_logs(
        run_info=[
            {
                "workdir": str(tmp_path / "does_not_exist"),
                "run_id": "forecaster-abc",
                "init_time": "202503010000",
            }
        ],
        label_map={},
        gpu_map={},
    )
    assert records == []


def test_parse_logs_no_metrics_files_is_skipped(tmp_path):
    workdir = tmp_path / "empty_run"
    workdir.mkdir()
    records = parse_logs(
        run_info=[
            {"workdir": str(workdir), "run_id": "x", "init_time": "202503010000"}
        ],
        label_map={},
        gpu_map={},
    )
    assert records == []


def test_parse_logs_model_type_from_run_id_prefix(tmp_path):
    for prefix, expected_type in [
        ("forecaster-c304", "forecaster"),
        ("interpolator-tmp-d5aa", "interpolator"),
    ]:
        workdir = tmp_path / prefix / "202503010000"
        workdir.mkdir(parents=True)
        (workdir / "slurm_metrics.log").write_text(SACCT_CONTENT)

        records = parse_logs(
            run_info=[
                {"workdir": str(workdir), "run_id": prefix, "init_time": "202503010000"}
            ],
            label_map={},
            gpu_map={},
        )
        assert records[0]["model_type"] == expected_type


def test_parse_logs_fallback_label_is_run_id(tmp_path):
    workdir = tmp_path / "env-abc" / "202503020000"
    workdir.mkdir(parents=True)
    (workdir / "slurm_metrics.log").write_text(SACCT_CONTENT)

    records = parse_logs(
        run_info=[
            {"workdir": str(workdir), "run_id": "env-abc", "init_time": "202503020000"}
        ],
        label_map={},
        gpu_map={},
    )
    assert records[0]["source"] == "env-abc"


def test_melt_for_dashboard_exposes_model_type_and_distribution_metrics():
    records = [
        {
            "source": "ModelA",
            "model_type": "forecaster",
            "init_time": "2025-03-01T00:00:00",
            "n_gpu": 1,
            "job_id": "111",
            "wall_time_s": 60.0,
            "gpu_hours": 1 / 60,
        },
        {
            "source": "ModelA",
            "model_type": "interpolator",
            "init_time": "2025-03-02T00:00:00",
            "n_gpu": 1,
            "job_id": "222",
            "wall_time_s": 120.0,
            "gpu_hours": 2 / 60,
        },
    ]
    data_json, sources, model_types = melt_for_dashboard(records)
    rows = json.loads(data_json)

    assert sources == ["ModelA"]
    assert model_types == ["forecaster", "interpolator"]
    # only wall_time_s and gpu_hours are present in the test records
    metrics_present = {r["metric"] for r in rows}
    assert metrics_present == {"Wall Time (min)", "GPU Hours"}
    # model_type must be present in every row
    assert all("model_type" in r for r in rows)


# Real `nvidia-smi dmon -s pucvmet -o DT` layout (Balfrin): column-name header,
# units header (contains 'Idx'), then one row per GPU on the node per sample.
DMON_DT_CONTENT = """\
#Date        Time         gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk  pviol  tviol     fb   bar1   ccpm  sbecc  dbecc    pci  rxpci  txpci
#YYYYMMDD    HH:MM:SS     Idx      W      C      C      %      %      %      %      %      %    MHz    MHz      %   bool     MB     MB     MB   errs   errs   errs   MB/s   MB/s
 20261203    10:11:23       0    300     27     47     80     40      0      0      0      0   1593   1215      0      0  20000      0      0      0      0      0      1      1
 20261203    10:11:23       1    100     25     43     10      0      0      0      0      0   1593    210      0      0   1000      0      0      0      0      0      1      1
 20261203    10:11:28       0    320     27     47     90     45      0      0      0      0   1593   1215      0      0  22000      0      0      0      0      0      1      1
 20261203    10:11:28       1    100     25     43     30      0      0      0      0      0   1593    210      0      0   1000      0      0      0      0      0      1      1
"""


def test_parse_gpu_metrics_dt_layout(tmp_path):
    log_file = tmp_path / "gpu_metrics.log"
    log_file.write_text(DMON_DT_CONTENT)

    result = parse_gpu_metrics_log(str(log_file))

    assert result["gpu_util_mean"] == pytest.approx((80 + 10 + 90 + 30) / 4)
    assert result["gpu_util_max"] == pytest.approx(90.0)
    assert result["gpu_mem_used_max"] == pytest.approx(22000.0)
    assert result["gpu_power_mean"] == pytest.approx((300 + 100 + 320 + 100) / 4)


def test_parse_gpu_metrics_filters_job_gpus(tmp_path):
    log_file = tmp_path / "gpu_metrics.log"
    log_file.write_text(DMON_DT_CONTENT)

    result = parse_gpu_metrics_log(str(log_file), gpu_ids={"0"})

    assert result["gpu_util_mean"] == pytest.approx(85.0)
    assert result["gpu_mem_used_mean"] == pytest.approx(21000.0)
    assert result["gpu_power_mean"] == pytest.approx(310.0)


# sacct output with TotalCPU/AllocCPUS, as written by inference_execute (Balfrin)
SACCT_CPU_CONTENT = """\
JobID|JobName|Elapsed|CPUTime|TotalCPU|AllocCPUS|MaxRSS|MaxVMSize|AveRSS|MaxDiskRead|MaxDiskWrite
462997|anemoi-inference|00:11:14|04:29:36|10:22.937|24|||||
462997.extern|extern|00:11:14|04:29:36|00:00:00|24|||||
462997.0|anemoi-inference|00:11:13|04:29:12|10:22.937|24|71661324K|0|71661324K|0|0
"""


def test_parse_sacct_cpu_util(tmp_path):
    log_file = tmp_path / "slurm_metrics.log"
    log_file.write_text(SACCT_CPU_CONTENT)

    result = parse_sacct_log(str(log_file))

    # 622.937 s CPU over 674 s x 24 cores
    assert result["cpu_util_pct"] == pytest.approx(100 * 622.937 / (674 * 24), abs=0.05)
    assert result["cpu_cores_busy"] == pytest.approx(622.937 / 674, abs=0.005)


def test_parse_sacct_without_cpu_fields(tmp_path):
    log_file = tmp_path / "slurm_metrics.log"
    log_file.write_text(SACCT_CONTENT)

    result = parse_sacct_log(str(log_file))
    assert "cpu_util_pct" not in result
    assert "cpu_cores_busy" not in result


@pytest.mark.parametrize(
    "value, expected",
    [("10:22.937", 622.937), ("01:02:03", 3723.0), ("1-00:00:01", 86401.0), ("", None)],
)
def test_parse_cpu_time(value, expected):
    from diagnostics import _parse_cpu_time

    assert _parse_cpu_time(value) == (pytest.approx(expected) if expected else None)


INFERENCE_LOG_CONTENT = """\
2026-12-03 11:22:38 INFO Loading Checkpoint(/path/inference-last.ckpt): 4 seconds.
2026-12-03 11:22:46 INFO Temporal downscaling step (2025-03-01 00:00:00): 4 seconds.
2026-12-03 11:22:50 INFO Post processor: AssignMask(mask=global/cutout_mask)
2026-12-03 11:23:18 INFO Temporal downscaling step (2025-03-01 06:00:00): 1 second.
2026-12-03 11:23:48 INFO Forecasting (2025-03-01 12:00:00): 1 minute 2 seconds.
2026-12-03 11:23:49 INFO Forecasting (2025-03-01 18:00:00): 0.4 seconds.
2026-12-03 11:23:50 INFO Forecasting (2025-03-02 00:00:00): 50 milliseconds.
"""


def test_parse_inference_log_sums_model_steps(tmp_path):
    from diagnostics import parse_inference_log

    log_file = tmp_path / "inference.log"
    log_file.write_text(INFERENCE_LOG_CONTENT)

    result = parse_inference_log(str(log_file))

    # checkpoint loading is not a model step
    assert result["n_model_steps"] == 5
    assert result["model_step_s"] == pytest.approx(4 + 1 + 62 + 0.4 + 0.05, abs=0.05)


def test_parse_inference_log_missing(tmp_path):
    from diagnostics import parse_inference_log

    assert parse_inference_log(str(tmp_path / "missing.log")) == {}


def test_parse_logs_model_step_share(tmp_path):
    workdir = tmp_path / "run"
    workdir.mkdir()
    (workdir / "slurm_metrics.log").write_text(SACCT_CPU_CONTENT)  # 674 s wall time
    log_file = tmp_path / "inference.log"
    log_file.write_text(INFERENCE_LOG_CONTENT)

    records = parse_logs(
        run_info=[
            {
                "workdir": str(workdir),
                "run_id": "temporal_downscaler-x",
                "init_time": "202503010000",
                "log": str(log_file),
            }
        ],
        label_map={},
        gpu_map={},
    )

    assert records[0]["model_step_pct"] == pytest.approx(100 * 67.45 / 674, abs=0.05)
