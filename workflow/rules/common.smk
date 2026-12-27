import logging
import copy
import re
from datetime import datetime, timedelta
import yaml
import hashlib
import json
from urllib.parse import urlparse

from evalml.config import MODEL_REGISTRY_ROOT
from data_input import inca, truth_type

CONFIG_ROOT = Path("config").resolve()
OUT_ROOT = Path(config["locations"]["output_root"])
# the experiment block is optional (e.g. for showcase/sandbox configs)
EXPERIMENT_CONFIG = config.get("experiment") or {}
# "anemoi_dataset", "jretrieve" or "inca"
TRUTH_TYPE = truth_type(config["truth"]["root"])

DATETIME_FORMAT = "%Y-%m-%dT%H:%M"
HASH_LENGTH = 4

# Fields that determine the inference ENVIRONMENT. Changing these requires a new venv/squashfs.
ENV_HASH_FIELDS = {
    "checkpoint",
    "extra_requirements",
    "disable_local_eccodes_definitions",
    "inference_venv",  # only when set: env_ids of squashfs runs are unchanged
}
# Fields excluded from ALL hashing (display/resource metadata only).
RUN_HASH_EXCLUDE = {
    "label",
    "inference_resources",
    "_is_candidate",
    "model_type",
    "expected_ic",
    "_label_config",
    "train_harmonise_sha256",
    "trained_with_harmonise",
    "cross_convention_reason",
    "allow_harmonise_hash_mismatch",
    "harmonise_hash_mismatch_reason",
}
# Fields excluded from baseline hashing (display metadata only).
BASELINE_HASH_EXCLUDE = {"label"}
TRUTH_HASH_EXCLUDE = {"label"}


# ============================================================================
# Utility Functions
# ============================================================================


def parse_timedelta(td):
    """Parse a string representing a time delta (e.g., '1d', '2h') into a timedelta object."""
    if not isinstance(td, str):
        raise ValueError("Expected a string in the format 'Xd' or 'Xh'")
    magnitude, unit = int(td[:-1]), td[-1]
    match unit:
        case "d":
            return timedelta(days=magnitude)
        case "h":
            return timedelta(hours=magnitude)
        case _:
            raise ValueError(
                f"Unsupported time unit: {unit}. Only 'd' and 'h' are supported."
            )


def generate_json_hash(obj: object) -> str:
    """Generate a short hash of a JSON-serializable object."""
    json_str = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(json_str.encode()).hexdigest()[:HASH_LENGTH]


# ============================================================================
# Configuration Parsing
# ============================================================================


def parse_reference_times():
    """Parse reference times from the configuration."""
    cfg = config["dates"]
    if isinstance(cfg, list):
        return [datetime.strptime(t, DATETIME_FORMAT) for t in cfg]
    if "file" in cfg:
        from evalml.dates_file import read_dates_file

        return [
            datetime.strptime(t, DATETIME_FORMAT)
            for t in read_dates_file(cfg["file"], cfg["sha256"])
        ]
    start = datetime.strptime(cfg["start"], DATETIME_FORMAT)
    end = datetime.strptime(cfg["end"], DATETIME_FORMAT)
    freq = parse_timedelta(cfg["frequency"])
    blacklist = {
        datetime.strptime(t, DATETIME_FORMAT) for t in cfg.get("blacklist", [])
    }
    times = []
    t = start
    while t <= end:
        if t not in blacklist:
            times.append(t)
        t += freq
    return times


def parse_regions():
    """Return a JSON list of region specs in config order.

    Each entry is either ``{"type": "bbox", "name": ..., "bbox": [...]}``
    or ``{"type": "shp", "name": ..., "path": ...}``, preserving the original
    order so the NetCDF region coordinate matches the config.
    """
    from evalml.config import PREDEFINED_REGIONS

    cfg = EXPERIMENT_CONFIG.get("stratification", {})
    root = cfg.get("root", "")
    result = []
    for entry in cfg.get("regions", []):
        if isinstance(entry, str):
            if entry in PREDEFINED_REGIONS:
                logging.getLogger("snakemake").info(
                    "Region %s found among the predefined regions (rectangles in lon/lat).  The evaluation will happen on the bounding box %s",
                    entry,
                    PREDEFINED_REGIONS[entry],
                )
                result.append(
                    {"type": "bbox", "name": entry, "bbox": PREDEFINED_REGIONS[entry]}
                )
            else:
                path = f"{root}/{entry}.shp"
                logging.getLogger("snakemake").info(
                    "Region %s not found in the predefined regions. Will try to locate file %s.",
                    entry,
                    path,
                )
                result.append({"type": "shp", "name": entry, "path": path})
        elif isinstance(entry, dict):
            name, bbox = next(iter(entry.items()))
            result.append({"type": "bbox", "name": name, "bbox": bbox})
    return json.dumps(result)


def parse_showcase_regions():
    """Parse showcase domains from config.

    Returns a dict mapping domain name -> {extent, projection, rotate, hours_per_revolution}.
    Named domains (strings) have extent=None and projection=None,
    meaning the plot script will fall back to the DOMAINS lookup.
    Custom domains carry their explicit extent and projection.
    rotate/hours_per_revolution only take effect when extent is None
    (full-globe domains).
    """
    result = {}
    for r in (
        config.get("showcase", {})
        .get("animations", {})
        .get("domains", ["globe", "europe", "switzerland"])
    ):
        if isinstance(r, str):
            result[r] = {
                "extent": None,
                "projection": None,
                "rotate": False,
                "hours_per_revolution": 96.0,
            }
        else:
            result[r["name"]] = {
                "extent": r.get("extent"),
                "projection": r.get("projection", "orthographic"),
                "rotate": r.get("rotate", False),
                "hours_per_revolution": r.get("hours_per_revolution", 96.0),
            }
    return result


# ============================================================================
# Run entries configuration management
# ============================================================================


def _checkpoint_uri_type(checkpoint_uri: str):
    parsed_url = urlparse(checkpoint_uri)
    if parsed_url.netloc in [
        "mlflow.ecmwf.int",
        "service.meteoswiss.ch",
        "servicedepl.meteoswiss.ch",
    ]:
        return "mlflow"
    elif parsed_url.netloc == "huggingface.co":
        if not parsed_url.path.endswith(".ckpt"):
            raise ValueError(
                f"Expected a .ckpt file for HuggingFace checkpoint URI. Got: {checkpoint_uri}"
            )
        return "huggingface"
    elif parsed_url.netloc == "":
        if Path(checkpoint_uri).exists():
            return "local"
        else:
            raise ValueError(f"Local checkpoint path does not exist: {checkpoint_uri}")
    else:
        raise ValueError(f"Unknown checkpoint URI type: {checkpoint_uri}")


def model_id(checkpoint_uri: str) -> str:
    """Generate a model ID based on the checkpoint URI."""
    ckpt_type = _checkpoint_uri_type(checkpoint_uri)
    if ckpt_type == "mlflow":
        fragment = checkpoint_uri.split("#")[-1]
        if "/models/" in fragment:
            parts = fragment.strip("/").split("/")
            if len(parts) >= 4 and parts[2] == "versions":
                return f"{parts[1]}-v{parts[3]}"[:HASH_LENGTH]
            return f"{parts[1]}-latest"[:HASH_LENGTH]
        return checkpoint_uri.split("/")[-1][:HASH_LENGTH]
    elif ckpt_type == "huggingface":
        return checkpoint_uri.split("/")[-1].split(".")[0]
    elif ckpt_type == "local":
        # A checkpoint resolved from the model registry keeps its registered name as
        # the id, so output paths and dashboards say "amber-ridge", not "ambe".
        try:
            return Path(checkpoint_uri).relative_to(MODEL_REGISTRY_ROOT).parts[0]
        except ValueError:
            return checkpoint_uri.split("/")[-2][:HASH_LENGTH]


def register_run(model_type, run_config, as_candidate=True):
    """Parse a run configuration and assign a unique env_id and run_id.

    Assigns two identifiers:
    - env_id: Identifies the inference environment (venv, squashfs). Shared across
             runs with the same checkpoint and extra_requirements.
    - run_id: Extends env_id with a hash of inference parameters (config YAML, steps).
             Ensures each unique run configuration has its own output directory.
    """
    run_cfg = copy.deepcopy(run_config)
    mid = model_id(run_cfg["checkpoint"])

    out = {}
    if model_type == "temporal_downscaler":
        forecaster = run_cfg.get("forecaster")
        if forecaster is None:
            run_cfg["forecaster"] = None
            env_dep_suffix = "analysis"
            run_dep_suffix = "analysis"
        else:
            # Register the upstream forecaster recursively
            dep_entry = register_run("forecaster", forecaster, as_candidate=False)
            out |= dep_entry
            dep_run_id = next(iter(dep_entry))
            dep_env_id = dep_entry[dep_run_id]["env_id"]
            run_cfg["forecaster"]["run_id"] = dep_run_id
            run_cfg["forecaster"]["env_id"] = dep_env_id
            env_dep_suffix = dep_env_id  # env_id determines environment dependency
            run_dep_suffix = dep_run_id  # run_id determines output dependency

    # Compute env_id (determines which venv/squashfs to use)
    e_hash = env_entry_hash(run_cfg, model_type)
    env_id_base = f"{model_type}-{mid}-{e_hash}"
    if model_type == "temporal_downscaler":
        env_id = f"{env_id_base}-on-{env_dep_suffix}"
    else:
        env_id = env_id_base

    # Compute run_id (extends env_id with run-specific config hash)
    r_hash = run_specific_hash(run_cfg, model_type)
    run_id = f"{env_id}/{r_hash}"

    run_cfg["env_id"] = env_id
    run_cfg["_is_candidate"] = as_candidate
    run_cfg["model_type"] = model_type
    out[run_id] = run_cfg
    return out


def collect_all_runs() -> dict:
    """Collect all runs defined in the configuration, including secondary runs."""
    runs: dict[str, dict] = {}
    for run_entry in config["runs"]:
        model_type = next(iter(run_entry))
        if model_type == "baseline":
            continue
        run_config = run_entry[model_type]
        for run_id, run_cfg in register_run(model_type, run_config).items():
            if run_id in runs and runs[run_id].get("_is_candidate", False):
                # Preserve candidates by not letting a dependency registration
                # (as_candidate=False) demote a run that was already registered as
                # an explicit candidate. Order in config["runs"] must not matter.
                run_cfg["_is_candidate"] = True
                run_cfg["label"] = runs[run_id].get("label")
            runs[run_id] = run_cfg
    # IC guard (evalml.ic_label): show the asserted IC convention in every label.
    for run_cfg in runs.values():
        ic = run_cfg.get("expected_ic")
        if ic and run_cfg.get("label") and f"[ic={ic}]" not in run_cfg["label"]:
            run_cfg["_label_config"] = run_cfg["label"]  # as written, for reference lookups
            run_cfg["label"] = f"{run_cfg['label']} [ic={ic}]"
    return runs


def collect_all_candidates():
    """Collect participating runs ('candidates') only."""
    runs = collect_all_runs()
    candidates = {}
    for run_id, run_config in runs.items():
        if run_config.get("_is_candidate", False):
            candidates[run_id] = run_config
    return candidates


def collect_all_envs() -> dict:
    """Collect unique inference environments from all registered runs.

    Returns a dict mapping env_id -> minimal environment config dict.
    """
    envs = {}
    for run_cfg in RUN_CONFIGS.values():
        env_id = run_cfg["env_id"]
        if env_id not in envs:
            envs[env_id] = {k: v for k, v in run_cfg.items() if k in ENV_HASH_FIELDS}
    return envs


def collect_all_baselines():
    """Collect all baselines defined in the configuration."""
    baselines = {}

    for run_entry in copy.deepcopy(config["runs"]):
        if "baseline" not in run_entry:
            continue
        baseline_config = run_entry["baseline"]
        baseline_id = f"baseline-{baseline_hash(baseline_config)}"
        baselines[baseline_id] = baseline_config

    return baselines


def resolve_reference_id(label: str) -> str:
    """Resolve a scorecard reference label to its participant ID.

    The reference can be a baseline (hash-based ID) or a candidate run
    ('env_id/config_hash'). Labels are unique across `runs` (config validation).
    """
    for baseline_id, cfg in BASELINE_CONFIGS.items():
        if cfg.get("label") == label:
            return baseline_id
    for run_id, cfg in RUN_CONFIGS.items():
        if cfg.get("_is_candidate", False) and label in (
            cfg.get("label"),
            cfg.get("_label_config"),
        ):
            return run_id
    available = [cfg.get("label") for cfg in BASELINE_CONFIGS.values()] + [
        cfg.get("label")
        for cfg in RUN_CONFIGS.values()
        if cfg.get("_is_candidate", False)
    ]
    raise ValueError(
        f"No baseline or candidate run with label {label!r} found. "
        f"Available labels: {available}"
    )


def experiment_participant_ids() -> list[str]:
    """Baseline ids and candidate run ids: the forecasts compared in the experiment."""
    return list(BASELINE_CONFIGS) + [
        run_id
        for run_id, run_config in RUN_CONFIGS.items()
        if run_config.get("_is_candidate", False)
    ]


def participant_data_dir(participant_id: str) -> Path:
    if participant_id in BASELINE_CONFIGS:
        return OUT_ROOT / f"data/baselines/{participant_id}"
    return OUT_ROOT / f"data/runs/{participant_id}"


def collect_experiment_participants():
    return {
        pid: participant_data_dir(pid) / f"verif_aggregated_{VERIF_HASH}.nc"
        for pid in experiment_participant_ids()
    }


def participant_valid_mask_files(wildcards) -> list[Path]:
    """Valid masks of all participants for one reference time (rule
    verification_valid_mask*), or none when experiment.score_on_common_points is
    unset."""
    if not COMMON_POINTS_PARAMS:
        return []
    return [
        participant_data_dir(pid)
        / f"{wildcards.init_time}/valid_mask_{VALID_MASK_HASH}.nc"
        for pid in experiment_participant_ids()
    ]


# -----------------------------------------------
# Hashing functions
# -----------------------------------------------


def env_entry_hash(run_config: dict, model_type: str) -> str:
    """Hash of fields that determine the inference environment only.

    The environment (venv, squashfs) must be rebuilt if any of these change:
    - checkpoint (different model)
    - extra_requirements (different dependencies)
    - disable_local_eccodes_definitions (different ECCODES setup)
    - For temporal downscalers: the forecaster's env_id (different upstream model)
    """
    cfg = {k: v for k, v in run_config.items() if k in ENV_HASH_FIELDS}
    if cfg.get("inference_venv") is None:
        cfg.pop("inference_venv", None)  # unset: env_ids of squashfs runs stay as they were
    configs_to_hash = [cfg]
    if model_type == "temporal_downscaler" and run_config.get("forecaster"):
        # environment depends on which forecaster model (not which run config)
        configs_to_hash.append(run_config["forecaster"].get("env_id"))
    return generate_json_hash(configs_to_hash)


def run_specific_hash(run_config: dict, model_type: str) -> str:
    """Hash of fields that affect inference outputs but not the environment.

    Changes to these fields create a new run_id (new outputs) but reuse the environment:
    - steps (lead times)
    - config YAML file contents (inference parameters)
    - output_variables (variables written to the GRIB outputs), only when set, so
      that run_ids of configs without it are unchanged; sorted and deduplicated,
      so that the order of the list does not matter
    - ensemble (members and seed), only when set, so that run_ids of deterministic
      runs are unchanged
    - For temporal downscalers: the forecaster's run_id (which run's outputs to read)
    """
    run_fields = {"steps": run_config["steps"]}
    if run_config.get("output_variables") is not None:
        run_fields["output_variables"] = sorted(set(run_config["output_variables"]))
    if run_config.get("ensemble") is not None:
        run_fields["ensemble"] = run_config["ensemble"]
    configs_to_hash = [run_fields]
    with open(run_config["config"], "r") as f:
        configs_to_hash.append(yaml.safe_load(f))
    if model_type == "temporal_downscaler" and run_config.get("forecaster"):
        # run output depends on which forecaster RUN was used (not just the env)
        configs_to_hash.append(run_config["forecaster"].get("run_id"))
    return generate_json_hash(configs_to_hash)


def warn_ensembles_without_output_variables(run_configs: dict) -> None:
    """Warn about ensemble runs without output_variables.

    They write every field for every member, which multiplies storage by the
    number of members.
    """
    for run_id, run_config in run_configs.items():
        ensemble = run_config.get("ensemble")
        if ensemble is not None and run_config.get("output_variables") is None:
            logging.getLogger("snakemake").warning(
                "Run %s is an ensemble of %d members without output_variables: every "
                "field is written for every member. Set output_variables to limit "
                "storage.",
                run_id,
                ensemble["members"],
            )


def baseline_hash(baseline_config: dict) -> str:
    """Hash of fields that determine baseline identity (excludes display/legacy metadata)."""
    cfg = {k: v for k, v in baseline_config.items() if k not in BASELINE_HASH_EXCLUDE}
    return generate_json_hash(cfg)


def master_hash() -> str:
    """Generate a short hash of all the configurable components of the workflow."""
    configs_to_hash = [config]
    for run_id, run_config in RUN_CONFIGS.items():
        configs_to_hash.append(
            {
                "env": env_entry_hash(run_config, run_config["model_type"]),
                "run": run_specific_hash(run_config, run_config["model_type"]),
            }
        )
    return generate_json_hash(configs_to_hash)


def truth_hash(truth_config: dict) -> str:
    """Generate a short hash of the configs for the truth data."""
    cfg = {k: v for k, v in truth_config.items() if k not in TRUTH_HASH_EXCLUDE}
    return generate_json_hash(cfg)


def verif_hash(full_config: dict) -> str:
    """Hash of all settings that affect verification outputs.

    Combines the truth source with verification-method settings so that
    changing any of them (e.g. switching lapse_rate_correction on/off, or
    changing the station_holdout selection) produces new output
    paths and unconditionally triggers a rerun.
    """
    truth_cfg = {
        k: v for k, v in full_config["truth"].items() if k not in TRUTH_HASH_EXCLUDE
    }
    experiment_verif_cfg = {
        "lapse_rate_correction": full_config.get("lapse_rate_correction", True),
        "station_holdout": HOLDOUT_STATIONS,
    }
    # Scoring on common points makes the scores depend on the other participants.
    # Added only when set, so that existing outputs keep their paths.
    if COMMON_POINTS_PARAMS:
        experiment_verif_cfg["score_on_common_points"] = {
            "params": sorted(COMMON_POINTS_PARAMS),
            "participants": sorted(experiment_participant_ids()),
        }
    return generate_json_hash({"truth": truth_cfg, "verif": experiment_verif_cfg})


def valid_mask_hash(full_config: dict) -> str:
    """Hash of the settings that determine a participant's valid mask: the truth
    points it is mapped to and the masked parameters."""
    truth_cfg = {
        k: v for k, v in full_config["truth"].items() if k not in TRUTH_HASH_EXCLUDE
    }
    return generate_json_hash(
        {"truth": truth_cfg, "params": sorted(COMMON_POINTS_PARAMS)}
    )


def holdout_dep(_):
    """Holdout station file dependency: the CSV written by rule
    station_holdout, or no input when experiment.station_holdout is unset."""
    return [HOLDOUT_FILE] if HOLDOUT_STATIONS else []


def run_uses_holdout(run_id: str) -> bool:
    """Whether the run's inference config consumes the holdout station file.

    The contract is the file name: an inference config that references
    HOLDOUT_WORKDIR_NAME (e.g. as the nudge_toward_observation filter's
    holdout_station_file) gets the file staged in its working directory.
    """
    with open(RUN_CONFIGS[run_id]["config"], "r") as f:
        return HOLDOUT_WORKDIR_NAME in f.read()


def truth_file_dep(_):
    """Truth file dependency tracked by Snakemake.

    - anemoi dataset: the dataset itself
    - INCA: the static topography file; the archive directory is not tracked
      because its modification time changes whenever new runs are archived
    - jretrieve: none (live query)
    """
    root = config["truth"]["root"]
    if TRUTH_TYPE == "anemoi_dataset":
        return [root]
    if TRUTH_TYPE == "inca":
        return [str(inca.topography_file(root))]
    return []


# Fail fast: verify the prerequisites of the truth source at workflow-build time
# so a misconfigured environment is caught at launch, before any (expensive)
# inference job runs.
if TRUTH_TYPE == "jretrieve":
    from data_input.jretrieve import check_prerequisites, parse_selection

    _, _jretrieve_stage, _, _ = parse_selection(config["truth"]["root"])
    check_prerequisites(_jretrieve_stage)
elif TRUTH_TYPE == "inca":
    inca.check_prerequisites(config["truth"]["root"])


TRUTH_HASH = truth_hash(config["truth"])
HOLDOUT_STATIONS = sorted(EXPERIMENT_CONFIG.get("station_holdout") or [])
HOLDOUT_FILE = (
    OUT_ROOT / f"data/station_holdout/{generate_json_hash(HOLDOUT_STATIONS)}.csv"
)
HOLDOUT_WORKDIR_NAME = "holdout_stations.csv"
REGIONS = parse_regions()
_showcase = config.get("showcase", {})
SHOWCASE_CONFIG = {
    "regions": parse_showcase_regions(),
    "params": _showcase.get("params", ["T_2M", "SP_10M"]),
    "fps": _showcase.get("animations", {}).get("frames_per_second", 2.0),
}
EXPERIMENT_PARAMS = EXPERIMENT_CONFIG.get(
    "params", ["T_2M", "TD_2M", "SP_10M", "PS", "PMSL", "TOT_PREC6"]
)
REFTIMES = parse_reference_times()
RUN_CONFIGS = collect_all_runs()
ENV_CONFIGS = collect_all_envs()
BASELINE_CONFIGS = collect_all_baselines()
COMMON_POINTS_PARAMS = EXPERIMENT_CONFIG.get("score_on_common_points") or []
# After RUN_CONFIGS and BASELINE_CONFIGS: the hash includes the participants
# when experiment.score_on_common_points is set.
VERIF_HASH = verif_hash(config)
VALID_MASK_HASH = valid_mask_hash(config)
EXPERIMENT_PARTICIPANTS = collect_experiment_participants()
# Fail fast: an inference config that consumes the holdout station file needs
# experiment.station_holdout to be set.
if not HOLDOUT_STATIONS:
    for _run_id in RUN_CONFIGS:
        if run_uses_holdout(_run_id):
            raise ValueError(
                f"Inference config {RUN_CONFIGS[_run_id]['config']} of run {_run_id} "
                f"references {HOLDOUT_WORKDIR_NAME}, but experiment.station_holdout "
                "is not set."
            )
warn_ensembles_without_output_variables(RUN_CONFIGS)


def evalml_parallel_launch(run_id: str) -> bool:
    """Whether inference_execute adds `runner.parallel.cluster=slurm` for this run: a deterministic
    (non-ensemble) run with more than one GPU (workflow/rules/inference.smk, cluster_gpus)."""
    rc = RUN_CONFIGS[run_id]
    if rc.get("ensemble"):
        return False
    res = rc.get("inference_resources")
    gpus = (res.get("gpu") if isinstance(res, dict) else getattr(res, "gpu", None)) if res is not None else None
    return int(gpus or 1) > 1


# improve_varda-crps: fail before any job when a z-harmonised forecaster run would not run its input
# in the main inference process (evalml.ic_label.check_no_spawn; also re-checked per init in
# inference_ic_check on the resolved configs).
from evalml.ic_label import check_no_spawn as _check_no_spawn

for _run_id, _rc in RUN_CONFIGS.items():
    if _rc.get("model_type") != "forecaster":
        continue
    with open(_rc["config"], "r") as _f:
        _icfg = yaml.safe_load(_f) or {}
    try:
        _check_no_spawn(_icfg, expected_ic=_rc.get("expected_ic"),
                        evalml_parallel=evalml_parallel_launch(_run_id))
    except ValueError as _e:
        raise ValueError(f"run {_run_id} ({_rc['config']}): {_e}") from None

# Canonical test-zharm plugin (board 1002/1021): a run whose inference config reads `test-zharm` must use
# an existing venv (`inference_venv`, probed by inference_venv_check); the evalml copy of the plugin
# (tools/crps-improve/vci-anemoi-inference) is retired, so squashfs + extra_requirements is refused.
from evalml.plugin_guard import uses_test_zharm as _uses_test_zharm

for _run_id, _rc in RUN_CONFIGS.items():
    if isinstance(_rc.get("config"), str) and Path(_rc["config"]).is_file():
        _icfg = yaml.safe_load(Path(_rc["config"]).read_text()) or {}
    else:
        _icfg = _rc.get("config") if isinstance(_rc.get("config"), dict) else {}
    if _uses_test_zharm(_icfg) and not _rc.get("inference_venv"):
        raise ValueError(
            f"run {_run_id}: input test-zharm needs `inference_venv` (the canonical plugin in the "
            f"workspace .venv); the evalml copy via extra_requirements is retired (board 1002)"
        )
    if _rc.get("inference_venv") and any(
        "vci-anemoi-inference" in str(r) for r in _rc.get("extra_requirements", [])
    ):
        raise ValueError(f"run {_run_id}: the retired evalml vci-anemoi-inference copy in extra_requirements")

# Probe + validate every distinct inference_venv at load (about 1 s each): a venv changed since its
# venv_check.json was written fails here, before any job, on every invocation.
from evalml.plugin_guard import probe_venv as _probe_venv, validate as _validate_venv

INFERENCE_VENV_PLUGIN = {}
_VENV_PROBES = {}
for _venv in sorted({_rc["inference_venv"] for _rc in RUN_CONFIGS.values() if _rc.get("inference_venv")}):
    _VENV_PROBES[_venv] = _probe_venv(_venv)
    INFERENCE_VENV_PLUGIN[_venv] = _validate_venv(
        _VENV_PROBES[_venv],
        config.get("canonical_plugin_dir") or "/scratch/mch/cosuna/varda-crps-improve/ws/packages/local",
    )

# Env drift (board 1111): an env id's venv_check.json is its first-seen record (written once, ancient()
# downstream). If the venv now differs (dists, editable anemoi-* git state, plugin or vci_harmonise
# file), the env id would silently mix two environments: refuse.
from evalml.env_identity import check_drift as _check_drift

for _env_id, _rc in sorted({_rc["env_id"]: _rc for _rc in RUN_CONFIGS.values()}.items()):
    _venv = _rc.get("inference_venv")
    _first = OUT_ROOT / f"data/runs/{_env_id}/venv_check.json"
    if _venv and _first.is_file():
        _check_drift(json.loads(_first.read_text()), _VENV_PROBES[_venv], _env_id, _first)


# improve_varda-crps dataset pins (evalml.dataset_pins, config/dataset_pins.yaml): every zarr an
# `expected_ic` run reads (its metadata patch's cutout) and the truth zarr must be referenced by its
# realpath, match its pin (uuid, .zattrs sha256, first/last date, frequency, variables) and cover every
# needed timestamp. Fails before any job; the report goes to provenance/datasets.json (onstart).
from evalml.dataset_pins import check_experiment as _check_dataset_pins, load_pins as _load_pins

DATASET_PINS_REPORT = _check_dataset_pins(
    RUN_CONFIGS,
    REFTIMES,
    config.get("truth", {}).get("root"),
    Path("resources/inference"),
    _load_pins(),
)
_scorecard = EXPERIMENT_CONFIG.get("scorecards") or {}
SCORECARD_CONFIGS = (
    _scorecard.get("sections", {}) if _scorecard.get("enabled", True) else {}
)


# Params with no value at lead time 0. Two distinct reasons land here:
# - period-accumulated params (TOT_PREC/tp) verify a [lead - period, lead]
#   window, so they have no value at lead times shorter than one step spacing
#   (e.g. no 0h precip map).
# - diagnostic params (e.g. CLCT/tcc in AIFS) aren't part of the model's input state,
#   so they're simply absent from the initial-state GRIB file written at step 0.
#   Cloud cover is prognostic in some models (Varda-single RC); listing it here
#   only drops their 0h animation frame.
# Short and canonical names both appear across the workflow (showcases vs maps).
PARAMS_WITHOUT_STEP_ZERO_VALUE = {
    "TOT_PREC",
    "tp",
    "CLCT",
    "tcc",
    "CLCL",
    "lcc",
    "CLCM",
    "mcc",
    "CLCH",
    "hcc",
    "SSRD",
    "ssrd",
}


def balfrin_cpus(mem_mb, actual_cpus=1, node_mem_mb=512_000, node_cpus=256):
    """Minimum cores to request on Balfrin based on memory usage.

    Balfrin CPU nodes have no per-job memory control: any job can consume the
    full node memory (512 GB / 256 cores).  To avoid starving other jobs,
    reserve cores proportional to expected memory so the scheduler implicitly
    limits total memory usage:

        cores = max(actual_cpus, ceil(mem_mb / node_mem_mb * node_cpus))
    """
    import math

    mem_cpus = math.ceil(mem_mb / node_mem_mb * node_cpus)
    return max(actual_cpus, mem_cpus)


def resolve_leadtimes(steps_spec, requested="all", param=None):
    """Lead times to compute for a single participant.

    A run or baseline produces only the lead times in its own ``steps`` spec
    (``start/stop/step``, hours). This returns those of the ``requested``
    selection that the participant actually produces — the literal ``"all"``
    (every produced lead time) or an explicit list of ints — so a 36h lead is
    never requested of an ICON-CH1 baseline (steps ``0/33/6``), nor a >120h
    lead of ICON-CH2. Explicitly requested lead times the participant cannot
    produce are skipped with a warning. For accumulated ``param``s, lead times
    shorter than one step spacing are dropped (no accumulation window).
    """
    start, end, step = map(int, steps_spec.split("/"))
    supported = set(range(start, end + 1, step))
    wanted = supported if requested == "all" else set(requested)

    unsupported = sorted(wanted - supported)
    if unsupported:
        logging.getLogger("snakemake").warning(
            "Skipping lead time(s) %sh: not produced by forecast steps '%s'.",
            unsupported,
            steps_spec,
        )

    valid = wanted & supported
    # Showcase-facing names encode an accumulation window as a numeric suffix
    # (e.g. "TOT_PREC1", "TOT_PREC6"); strip it before checking membership so
    # those aggregated variants are recognized the same as their base param.
    base_param = re.sub(r"\d+$", "", param) if param else param
    if (
        param in PARAMS_WITHOUT_STEP_ZERO_VALUE
        or base_param in PARAMS_WITHOUT_STEP_ZERO_VALUE
    ):
        # For aggregated params (e.g. TOT_PREC6), the accumulation window encoded
        # in the suffix is the minimum valid lead time — not the run's step spacing.
        # At shorter leads the de-accumulation window doesn't fit (prev_lt < 0),
        # so the frame would fall back to showing a raw cumulative total.
        agg_match = re.search(r"\d+$", param) if param and base_param != param else None
        min_lt = int(agg_match.group()) if agg_match else step
        valid = {lt for lt in valid if lt >= min_lt}
    return sorted(valid)


def scoremap_runtime(wc):
    """SLURM runtime (minutes) for a scoremap job, which loops over all reference
    times. Accumulated parameters (TOT_PREC*) re-accumulate hourly analysis
    fields up to the lead time, so they scale with it. Per-reftime costs measured
    on Balfrin (MRB-980, REA-L-CH1 truth): ~4 s, plus ~0.3 s per lead hour for
    accumulated parameters; 1.5x headroom, at least 60 min."""
    import math

    seconds = 4.0
    if wc.param.startswith("TOT_PREC"):
        seconds += 0.3 * int(wc.leadtime)
    return max(60, math.ceil(1.5 * len(REFTIMES) * seconds / 60))


def run_grib_root(run_id, init_time):
    """``grib/`` directory of a run's inference output (one sub-directory per member
    for an ensemble). Verification reads it, with ``members_flag`` for an ensemble."""
    return Path(OUT_ROOT) / f"data/runs/{run_id}/{init_time}/grib"


def run_grib_dir(run_id, init_time):
    """GRIB directory of a run's inference output, as read by downstream rules.

    Deterministic runs write ``grib/``; ensemble runs write ``grib/{NNN}/`` per member.
    Plots, SAL, score maps and MEC read member 001 only; verification reads all
    members (``run_grib_root`` and ``members_flag``).
    """
    base = run_grib_root(run_id, init_time)
    if RUN_CONFIGS[run_id].get("ensemble") is not None:
        return base / "001"
    return base


def ensemble_members(run_id) -> int | None:
    """Number of members of an ensemble run, None for a deterministic run."""
    ensemble = RUN_CONFIGS[run_id].get("ensemble")
    return None if ensemble is None else ensemble["members"]


def config_snapshot_dir(wildcards) -> str:
    """provenance/ dir of the experiment, holding the config snapshot taken at workflow start
    (evalml.config_snapshot). The main process also exports it as EVALML_CONFIG_SNAPSHOT_DIR."""
    experiment = getattr(wildcards, "experiment", None) or EXPERIMENT_NAME
    return str((OUT_ROOT / "results" / experiment / "provenance").resolve())


def ic_check_dep(wildcards) -> list:
    """IC guard file (rule inference_ic_check) of a forecaster run; none for other runs."""
    if RUN_CONFIGS.get(wildcards.run_id, {}).get("model_type") != "forecaster":
        return []
    return [OUT_ROOT / f"data/runs/{wildcards.run_id}/{wildcards.init_time}/ic_label.json"]


def members_flag(wildcards):
    """``--members N`` for an ensemble run (``{run_id}`` wildcard), else empty: the
    verification scripts then read every ``grib/{NNN}/`` and fail on a missing member.
    """
    members = ensemble_members(wildcards.run_id)
    return "" if members is None else f"--members {members}"


def ensemble_scaled(base, per_member, unit=None):
    """Resource callable: ``base`` for deterministic runs, ``base + N * per_member``
    for an ensemble of N members (``{run_id}`` wildcard); as a string with ``unit``
    appended (e.g. ``"m"`` for a runtime) when ``unit`` is given."""

    def resource(wc):
        members = ensemble_members(wc.run_id)
        value = base if members is None else base + members * per_member
        return value if unit is None else f"{value}{unit}"

    return resource


def scoring_cpus(wc, attempt=1):
    """CPUs of verification_metrics; for an ensemble 1784 MB each (the memory per CPU
    of a Balfrin postproc node), an even number, and 2 more on a retry.

    Lead times are scored in groups of 2, so the memory grows with the members but not
    with the lead times: 20 members on the ICON-CH1 1 km grid peak at 9.0 GiB (GNU time,
    6 CPUs; sacct MaxRSS is far too low). Fewer members get at least 4 CPUs.
    """
    members = ensemble_members(wc.run_id)
    if members is None:
        return balfrin_cpus(10_000, actual_cpus=8)
    mem_mb = 5_200 + 275 * members  # 20 members: 10_700, 19 % above the peak
    return max(4, 2 * -(-mem_mb // (2 * 1_784))) + 2 * (attempt - 1)


def scoring_mem_mb(wc, attempt=1):
    """Memory of verification_metrics (see scoring_cpus)."""
    if ensemble_members(wc.run_id) is None:
        return 10_000
    return 1_784 * scoring_cpus(wc, attempt)


def steps_per_group_flag(wildcards):
    """Ensembles are scored 2 lead times at a time, to limit the memory."""
    return "" if ensemble_members(wildcards.run_id) is None else "--steps_per_group 2"


for _run_id, _rc in RUN_CONFIGS.items():
    if _rc.get("ensemble") is not None:
        logging.getLogger("snakemake").warning(
            "Run %s is an ensemble of %d members: verification scores the ensemble "
            "mean and the ensemble scores over all members; plots, SAL, score maps "
            "and MEC use member 001 only.",
            _run_id,
            _rc["ensemble"]["members"],
        )
