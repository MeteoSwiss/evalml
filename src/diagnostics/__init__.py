"""System-performance diagnostics for inference jobs."""

import logging
import math
import re
from datetime import datetime
from pathlib import Path

LOG = logging.getLogger(__name__)

# Columns exposed as distribution metrics in the dashboard
SYSMETRICS_COLS = {
    "wall_time_s": "Wall Time (min)",
    "gpu_hours": "GPU Hours",
    "max_rss_mb": "Peak CPU Memory (MB)",
    "cpu_util_pct": "Mean CPU Util (%)",
    "cpu_cores_busy": "Mean Busy CPU Cores",
    "model_step_pct": "Model Step Share of Wall Time (%)",
    "gpu_util_mean": "Mean GPU Util (%)",
    "gpu_util_max": "Peak GPU Util (%)",
    "gpu_mem_used_mean": "Mean GPU Memory (MiB)",
    "gpu_mem_used_max": "Peak GPU Memory (MiB)",
    "gpu_power_mean": "Mean GPU Power (W)",
}


def _parse_elapsed(s: str) -> float | None:
    """Parse sacct elapsed 'D-HH:MM:SS' or 'HH:MM:SS' → seconds."""
    s = s.strip()
    try:
        if "-" in s:
            days, rest = s.split("-", 1)
            h, m, sec = rest.split(":")
            return int(days) * 86400 + int(h) * 3600 + int(m) * 60 + int(sec)
        h, m, sec = s.split(":")
        return int(h) * 3600 + int(m) * 60 + int(sec)
    except Exception:
        return None


def _parse_cpu_time(s: str) -> float | None:
    """Parse sacct TotalCPU '[D-][HH:]MM:SS[.mmm]' → seconds."""
    s = s.strip()
    if not s:
        return None
    try:
        days = 0
        if "-" in s:
            d, s = s.split("-", 1)
            days = int(d)
        parts = [float(p) for p in s.split(":")]
        if len(parts) == 2:
            parts = [0.0, *parts]
        if len(parts) != 3:
            return None
        h, m, sec = parts
        return days * 86400 + h * 3600 + m * 60 + sec
    except ValueError:
        return None


def _parse_memory(s: str) -> float | None:
    """Parse sacct memory string ('2048K', '1.5M', '0.5G') → MB."""
    s = s.strip()
    if not s or s == "0":
        return None
    try:
        if s.endswith("K"):
            return float(s[:-1]) / 1024
        if s.endswith("M"):
            return float(s[:-1])
        if s.endswith("G"):
            return float(s[:-1]) * 1024
        return float(s) / (1024 * 1024)
    except ValueError:
        return None


def parse_sacct_log(log_path: str) -> dict:
    """Parse slurm_metrics.log (sacct --parsable2 output) → metric dict.

    Extracts wall_time_s from the parent job record (no dot in JobID) and
    max_rss_mb as the maximum MaxRSS across all step records.
    """
    path = Path(log_path)
    if not path.exists() or path.stat().st_size == 0:
        return {}

    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if len(lines) < 2:
        return {}

    headers = [h.strip() for h in lines[0].split("|")]
    rows = []
    for line in lines[1:]:
        fields = [f.strip() for f in line.split("|")]
        if len(fields) >= len(headers):
            rows.append(dict(zip(headers, fields)))

    if not rows:
        return {}

    result: dict = {}

    # Elapsed from the parent job record (no dot in JobID, no 'batch'/'extern' suffix)
    for row in rows:
        job_id = row.get("JobID", "")
        if "." not in job_id and not job_id.endswith(("batch", "extern")):
            val = _parse_elapsed(row.get("Elapsed", ""))
            if val is not None:
                result["wall_time_s"] = val
            # CPU time used (all steps) over wall time = mean number of busy
            # cores (~1 for a single-threaded bottleneck); over the allocated
            # CPU time = utilisation of the allocation (100 % = all cores busy).
            cpu_s = _parse_cpu_time(row.get("TotalCPU", ""))
            if cpu_s is not None and val:
                result["cpu_cores_busy"] = round(cpu_s / val, 2)
                try:
                    n_cpu = int(row.get("AllocCPUS", ""))
                except ValueError:
                    n_cpu = 0
                if n_cpu > 0:
                    result["cpu_util_pct"] = round(100 * cpu_s / (val * n_cpu), 1)
            break

    # MaxRSS: take the maximum across all step rows (parent job entry is 0)
    rss_vals = [
        v
        for row in rows
        if (v := _parse_memory(row.get("MaxRSS", ""))) is not None and v > 0
    ]
    if rss_vals:
        result["max_rss_mb"] = round(max(rss_vals), 1)

    return result


def _dmon_row(col_names: list[str], fields: list[str]) -> dict[str, str]:
    """Map an nvidia-smi dmon data row onto the column-name header.

    With ``-o DT`` the header reads ``#Date Time gpu pwr ...`` and aligns with
    the data. Some layouts prefix the header with a row-type label (``# gpu ...``)
    that has no data column, so align the columns from the right.
    """
    offset = len(col_names) - len(fields)
    if offset < 0:
        return {}
    return dict(zip(col_names[offset:], fields))


def parse_gpu_metrics_log(log_path: str, gpu_ids: set[str] | None = None) -> dict:
    """Parse gpu_metrics.log (nvidia-smi dmon) → GPU utilisation/memory/power dict.

    ``gpu_ids`` restricts the statistics to these nvidia-smi GPU indices (the
    GPUs allocated to the job); nvidia-smi on a shared node reports all GPUs.
    """
    path = Path(log_path)
    if not path.exists() or path.stat().st_size == 0:
        return {}

    col_names: list[str] | None = None
    rows: list[dict[str, str]] = []

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            tokens = line.lstrip("#").split()
            # The column-name header contains 'sm'; the units header does not.
            if "sm" in tokens:
                col_names = tokens
            continue
        if col_names is None:
            continue
        row = _dmon_row(col_names, line.split())
        if not row:
            continue
        if gpu_ids:
            idx = row.get("gpu", row.get("Idx"))
            if idx is not None and idx not in gpu_ids:
                continue
        rows.append(row)

    if not rows:
        return {}

    def _vals(col: str) -> list[float]:
        out = []
        for r in rows:
            try:
                v = float(r[col])
            except (KeyError, ValueError):
                continue
            if math.isfinite(v):
                out.append(v)
        return out

    result: dict = {}

    sm = _vals("sm")
    if sm:
        result["gpu_util_mean"] = round(sum(sm) / len(sm), 1)
        result["gpu_util_max"] = round(max(sm), 1)

    fb = _vals("fb")
    if fb:
        result["gpu_mem_used_mean"] = round(sum(fb) / len(fb), 1)
        result["gpu_mem_used_max"] = round(max(fb), 1)

    pwr = _vals("pwr")
    if pwr:
        result["gpu_power_mean"] = round(sum(pwr) / len(pwr), 1)

    return result


_STEP_TIMER_RE = re.compile(
    r" INFO (?:Forecasting|Temporal downscaling step) \(.*\): (?P<duration>.*)\.$"
)
_DURATION_PART_RE = re.compile(
    r"(?P<value>\d+(?:\.\d+)?) (?P<prefix>milli|micro|nano)?(?P<unit>second|minute|hour|day|week)s?"
)
_UNIT_S = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}
_PREFIX = {None: 1, "milli": 1e-3, "micro": 1e-6, "nano": 1e-9}


def _parse_human_duration(text: str) -> float | None:
    """Parse anemoi-utils ``seconds_to_human`` output ('1 minute 3 seconds') → seconds."""
    if text.strip() == "instantaneous":
        return 0.0
    parts = list(_DURATION_PART_RE.finditer(text))
    if not parts:
        return None
    return sum(
        float(m["value"]) * _UNIT_S[m["unit"]] * _PREFIX[m["prefix"]] for m in parts
    )


def parse_inference_log(log_path: str) -> dict:
    """Sum the model step timers in an anemoi-inference log.

    anemoi-inference times each model step ('Forecasting (...): 2 seconds.',
    'Temporal downscaling step (...): 1 second.'); everything else (input
    reading, post-processing, output writing, start-up) is not timed. The
    timers are truncated to whole seconds above 1 s, so the sum underestimates
    the model time somewhat.
    """
    path = Path(log_path)
    if not path.exists():
        return {}
    total = 0.0
    n_steps = 0
    with open(path, errors="replace") as fh:
        for line in fh:
            m = _STEP_TIMER_RE.search(line.rstrip())
            if m and (secs := _parse_human_duration(m["duration"])) is not None:
                total += secs
                n_steps += 1
    if n_steps == 0:
        return {}
    return {"model_step_s": round(total, 1), "n_model_steps": n_steps}


def parse_run_metrics(workdir: str, log_path: str | None = None) -> dict:
    """Read sacct and GPU metric files from a run's workdir and merge them."""
    wd = Path(workdir)
    result: dict = {}

    result.update(parse_sacct_log(str(wd / "slurm_metrics.log")))
    gpus_file = wd / "slurm_step_gpus"
    gpu_ids = None
    if gpus_file.exists():
        gpu_ids = {g for g in gpus_file.read_text().strip().split(",") if g} or None
    result.update(parse_gpu_metrics_log(str(wd / "gpu_metrics.log"), gpu_ids))

    if log_path:
        result.update(parse_inference_log(log_path))

    job_id_file = wd / "slurm_job_id"
    if job_id_file.exists():
        result["job_id"] = job_id_file.read_text().strip()

    return result


def parse_logs(
    run_info: list[dict],
    label_map: dict[str, str],
    gpu_map: dict[str, int],
) -> list[dict]:
    """Parse Slurm metric files and return one record per (run, init_time).

    Parameters
    ----------
    run_info  : list of dicts with keys 'workdir', 'run_id', 'init_time'.
    label_map : {run_id: human-readable label}.
    gpu_map   : {run_id: n_gpu}.
    """
    records: list[dict] = []

    for spec in run_info:
        workdir = spec["workdir"]
        run_id = spec["run_id"]
        init_time_str = spec["init_time"]

        wd = Path(workdir)
        if not wd.exists():
            LOG.warning("Workdir not found, skipping: %s", workdir)
            continue

        label = label_map.get(run_id, run_id)
        n_gpu = int(gpu_map.get(run_id, 1))
        model_type = run_id.split("-")[0]

        try:
            raw = parse_run_metrics(workdir, spec.get("log"))
        except Exception as exc:
            LOG.warning("Failed to parse metrics for %s: %s", workdir, exc)
            continue

        if not raw:
            LOG.warning("No metrics found for %s, skipping", workdir)
            continue

        wall_s = raw.get("wall_time_s")
        gpu_hours = round(wall_s / 3600 * n_gpu, 4) if wall_s is not None else None
        if wall_s and raw.get("model_step_s") is not None:
            raw["model_step_pct"] = round(100 * raw["model_step_s"] / wall_s, 1)

        try:
            init_iso = datetime.strptime(init_time_str, "%Y%m%d%H%M").isoformat()
        except ValueError:
            init_iso = init_time_str

        records.append(
            {
                "source": label,
                "run_id": run_id,
                "model_type": model_type,
                "init_time": init_iso,
                "n_gpu": n_gpu,
                "gpu_hours": gpu_hours,
                **raw,
            }
        )

    LOG.info("Parsed %d run specs → %d records", len(run_info), len(records))
    return records


def melt_for_dashboard(records: list[dict]) -> tuple[str, list[str], list[str]]:
    """Convert wide-format system metrics records to long format for Vega-Lite.

    Returns (json_string, sorted_source_list, sorted_model_type_list).
    """
    import json

    long_records = []
    for r in records:
        base = {
            k: r.get(k)
            for k in ("source", "model_type", "init_time", "n_gpu", "job_id")
        }
        for col, label in SYSMETRICS_COLS.items():
            if r.get(col) is not None:
                value = r[col] / 60 if col == "wall_time_s" else r[col]
                long_records.append({**base, "metric": label, "value": round(value, 2)})

    sources = sorted({r["source"] for r in records if r["source"] is not None})
    model_types = sorted({r.get("model_type") or "unknown" for r in records})
    return json.dumps(long_records), sources, model_types
