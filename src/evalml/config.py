from datetime import datetime, timedelta
import re
from math import isfinite
from pathlib import Path
from typing import Dict, List, Any, ClassVar, FrozenSet, Literal, Optional, Union

from pydantic import BaseModel, Field, RootModel, field_validator, model_validator

PROJECT_ROOT = Path(__file__).parents[2]

MODEL_REGISTRY_ROOT = Path("/store_new/mch/msopr/ml/models")
REGISTERED_MODEL_PATTERN = re.compile(r"^[a-z]+-[a-z]+$")

PREDEFINED_REGIONS: Dict[str, List[float]] = {
    "global": [-180, 180, -90, 90],
    "icon": [1.5, 16, 43, 49.5],
}


class Dates(BaseModel):
    """Start/stop of the hindcast period and the launch frequency."""

    start: str = Field(
        ...,
        description="First forecast initialisation as an ISO-8601 formatted string.",
    )
    end: str = Field(
        ...,
        description="Last forecast initialisation as an ISO-8601 formatted string.",
    )
    frequency: str = Field(
        ...,
        description="Time between initialisations. Must be a combination of a number and a time unit (h or d).",
        pattern=r"^\d+[hd]$",
    )
    blacklist: List[str] = Field(
        default_factory=list,
        description="Optional list of initialisation dates (ISO-8601) to exclude from processing.",
    )


class ExplicitDates(RootModel[List[str]]):
    """Explicit list of initialisation dates as ISO-8601 formatted strings."""


class AnemoiInferenceConfig(RootModel[Dict[str, Any]]):
    """Configuration for the Anemoi inference workflow."""


class InferenceResources(BaseModel):
    slurm_partition: str | None = Field(
        None,
        description="The Slurm partition to use for inference jobs, e.g. 'short-shared'.",
    )
    cpus_per_task: int | None = Field(
        None,
        description="Number of CPUs per task to request.",
    )
    mem_mb_per_cpu: int | None = Field(
        None,
        description="Memory (in MB) per CPU to request.",
    )
    runtime: str | None = Field(
        None,
        description="Maximum runtime for the job, e.g. '20m', '2h', '01:30:00'.",
    )
    gpu: int | None = Field(
        None,
        description="Number of GPUs to request.",
    )
    tasks: int | None = Field(
        None,
        description="Number of tasks per submission.",
    )


class RunConfig(BaseModel):
    # Identity contract: fields that determine the inference ENVIRONMENT (venv, squashfs).
    # Changing any of these requires a new environment to be built.
    ENV_FIELDS: ClassVar[FrozenSet[str]] = frozenset(
        {"checkpoint", "extra_requirements", "disable_local_eccodes_definitions"}
    )
    checkpoint: str = Field(
        ...,
        description="The model checkpoint to use. Can be an MLflow run URL, a Hugging Face `.ckpt` URL, "
        "a local checkpoint path, or a registered model name (e.g. 'amber-ridge') resolved "
        f"against {MODEL_REGISTRY_ROOT}.",
    )
    label: str | None = Field(
        None,
        description="The label for the run that will be used in experiment results such as reports and figures.",
    )
    steps: str = Field(
        ...,
        description=(
            "Forecast lead times in hours, formatted as 'start/end/step'. "
            "The range includes the start lead time and continues with the given step "
            "until reaching or exceeding the end lead time. "
            "Example: '0/120/6' for lead times every 6 hours up to 120 h, "
            "or '0/33/6' up to 30 h."
        ),
    )
    extra_requirements: List[str] = Field(
        default_factory=list,
        description="List of extra dependencies to install for this model. "
        "These will be added to the requirements.txt file in the run directory.",
    )
    inference_resources: InferenceResources | None = Field(
        None,
        description="Resource requirements for inference jobs (optional; defaults handled externally).",
    )

    disable_local_eccodes_definitions: bool = Field(
        False,
        description="If true, the ECCODES_DEFINITION_PATH environment variable will not be set to the COSMO local definitions.",
    )
    config: Dict[str, Any] | str

    model_config = {"extra": "forbid"}

    @field_validator("checkpoint")
    def resolve_registered_model(cls, v: str) -> str:
        """Resolve a registered model name (e.g. 'amber-ridge') to its checkpoint path."""
        if not REGISTERED_MODEL_PATTERN.match(v):
            return v
        model_dir = MODEL_REGISTRY_ROOT / v
        if not model_dir.is_dir():
            raise ValueError(
                f"Registered model '{v}' not found in the model registry: {model_dir}"
            )
        checkpoint = model_dir / "inference-last.ckpt"
        if not checkpoint.exists():
            raise ValueError(
                f"Registered model '{v}' has no 'inference-last.ckpt' in {model_dir}"
            )
        return str(checkpoint)

    @field_validator("steps")
    def validate_steps(cls, v: str) -> str:
        if "/" not in v:
            raise ValueError(
                f"Steps must follow the format 'start/stop/step', got '{v}'"
            )
        parts = v.split("/")
        if len(parts) != 3:
            raise ValueError("Steps must be formatted as 'start/end/step'.")
        try:
            start, end, step = map(int, parts)
        except ValueError:
            raise ValueError("Start, end, and step must be integers.")
        if start > end:
            raise ValueError(
                f"Start ({start}) must be less than or equal to end ({end})."
            )
        if step <= 0:
            raise ValueError(f"Step ({step}) must be a positive integer.")
        return v


class ForecasterConfig(RunConfig):
    """Single training run stored in MLflow."""

    config: Dict[str, Any] | str = Field(
        default_factory=lambda _: str(
            PROJECT_ROOT / "resources" / "inference" / "configs" / "forecaster.yaml"
        ),
        description="Configuration for the forecaster run. Can be a dictionary of parameters or a path to a configuration file."
        "By default, it will point to resources/inference/configs/forecaster.yaml in the evalml repository.",
    )


class TemporalDownscalerConfig(RunConfig):
    """Single training run stored in MLflow."""

    config: Dict[str, Any] | str = Field(
        default_factory=lambda _: str(
            PROJECT_ROOT
            / "resources"
            / "inference"
            / "configs"
            / "temporal_downscaler.yaml"
        ),
        description="Configuration for the temporal downscaler run. Can be a dictionary of parameters or a path to a configuration file. "
        "By default, it will point to resources/inference/configs/temporal_downscaler.yaml in the evalml repository.",
    )

    forecaster: ForecasterConfig | None = Field(
        None,
        description="Configuration for the forecaster run that this temporal downscaler is based on.",
    )


class BaselineConfig(BaseModel):
    """Configuration for a single baseline to include in the verification."""

    model_config = {"extra": "forbid"}

    label: str = Field(
        ...,
        min_length=1,
        description="Label for the baseline that will be used in experiment results such as reports and figures.",
    )
    root: str = Field(
        ...,
        min_length=1,
        description="Root directory where the baseline data is stored.",
    )
    steps: str = Field(
        ...,
        description="Forecast steps to be used from baseline, e.g. '10/120/1'.",
        pattern=r"^\d*/\d*/\d*$",
    )
    member: str = Field(
        "000",
        description=(
            "Ensemble member to use: '000'/'control' for control, 'median' for the "
            "pre-computed median, 'mean' to average all members, or any 3-digit member ID. "
            "WARNING: when using 'median' with temporally aggregated parameters (e.g. 6-hourly "
            "precipitation), do NOT aggregate the hourly median — this introduces a significant "
            "negative bias. Instead, read the corresponding pre-aggregated median files "
            "(e.g. ..._median06h). Ensure the baseline data files match the aggregation period."
        ),
    )


class TruthConfig(BaseModel):
    """Configuration for the truth data used in the verification."""

    label: str = Field(
        ...,
        min_length=1,
        description="Label that will be used in experiment results such as reports and figures.",
    )
    root: str = Field(
        ...,
        min_length=1,
        description=(
            "Truth source: an anemoi '.zarr' analysis (e.g. KENDA), the INCA-CH "
            "archive (a path with an 'INCA' directory), or 'jretrievedwh:<selector>' "
            "for DWH station observations."
        ),
    )


class ForecasterItem(BaseModel):
    forecaster: ForecasterConfig


class TemporalDownscalerItem(BaseModel):
    temporal_downscaler: TemporalDownscalerConfig


class BaselineItem(BaseModel):
    baseline: BaselineConfig


class ScoreMapsConfig(BaseModel):
    """Parameters controlling which score map plots are produced."""

    enabled: bool = Field(
        default=False,
        description="Whether to produce score maps (computationally intensive).",
    )
    params: List[str] = Field(
        default=["T_2M"],
        description=(
            "List of parameters to plot. Supported values: T_2M, TD_2M, U_10M, V_10M, "
            "PS, PMSL, SP_10M (derived from U_10M/V_10M), TOT_PREC1, TOT_PREC6, TOT_PREC24 "
            "(period-accumulated precipitation, period encoded in the name), and the "
            "derive-diagnostic fields DD_10M, RELHUM_2M, TW_2M (derived from their "
            "components when a source lacks them), HZEROCL, SNOWLMT, CAPE_ML, CIN_ML, "
            "CAPE_MU, CIN_MU, TOT_SNOW1/6/24."
        ),
    )
    leadtimes: List[int] = Field(
        default=[6, 24],
        description="List of lead times (hours) to plot.",
    )
    scores: List[str] = Field(
        default=["BIAS"],
        description="List of verification scores to plot. Supported: BIAS, RMSE, MAE.",
    )
    regions: List[str] = Field(
        default=["switzerland"],
        description="List of regions to plot (e.g. switzerland, centraleurope).",
    )
    seasons: List[str] = Field(
        default=["all"],
        description="List of seasons to plot ('all', 'DJF', 'MAM', 'JJA', 'SON').",
    )
    init_hours: List[str] = Field(
        default=["all"],
        description=(
            "List of initialization hours to plot. Use 'all' for the unstratified "
            "view, or zero-padded hour strings like '00', '06', '12', '18'."
        ),
    )
    participants: Optional[List[str]] = Field(
        default=None,
        description=(
            "Labels of the runs and baselines to compute score maps for. Omit to "
            "include every participant. Score maps loop over all reference times, so "
            "leaving out costly sources (e.g. an ensemble-mean baseline) saves a lot "
            "of compute."
        ),
    )

    model_config = {"extra": "forbid"}


class SalConfig(BaseModel):
    """SAL (Structure–Amplitude–Location; Wernli et al. 2008) per-init precip
    scores, computed for every run and baseline when enabled and written to
    per-participant CSVs."""

    enabled: bool = Field(
        default=False,
        description="Whether to compute SAL scores.",
    )
    params: List[str] = Field(
        default=["TOT_PREC6"],
        description="Accumulated precip params to score, period encoded in the name (e.g. TOT_PREC6).",
    )
    leadtimes: List[int] = Field(
        default=[6, 12, 18, 24, 30],
        description="List of lead times (hours) to score.",
    )
    grid_extent: List[float] = Field(
        default=[-1.0, 18.0, 42.0, 50.5],
        description=(
            "SAL raster extent [lon_min, lon_max, lat_min, lat_max] in degrees "
            "(PlateCarree). Both forecast and truth are remapped onto this "
            "raster. The default is the ICON-CH1 analysis bounding box; keep it "
            "close to the truth's footprint, since cells outside it only repeat "
            "the nearest border value."
        ),
    )
    grid_step_lat: float = Field(
        default=0.01,
        gt=0,
        description="SAL raster latitude spacing in degrees.",
    )
    grid_step_lon: float = Field(
        default=0.0145,
        gt=0,
        description=(
            "SAL raster longitude spacing in degrees. Choose grid_step_lat and "
            "grid_step_lon so cells are metrically near-square at the extent's "
            "central latitude (pysteps' Location term assumes square pixels)."
        ),
    )

    @field_validator("grid_extent")
    @classmethod
    def validate_grid_extent(cls, v: List[float]) -> List[float]:
        if len(v) != 4:
            raise ValueError(
                f"sal.grid_extent must be [lon_min, lon_max, lat_min, lat_max]; got {v}."
            )
        lon_min, lon_max, lat_min, lat_max = v
        if not (
            all(isfinite(x) for x in v)
            and -180.0 <= lon_min < lon_max <= 180.0
            and -90.0 <= lat_min < lat_max <= 90.0
        ):
            raise ValueError(
                "sal.grid_extent needs finite, increasing bounds with lon in "
                f"[-180, 180] and lat in [-90, 90]; got {v}."
            )
        return v

    @field_validator("params")
    @classmethod
    def validate_params_are_precip(cls, v: List[str]) -> List[str]:
        bad = [p for p in v if not p.startswith("TOT_PREC")]
        if bad:
            raise ValueError(
                "sal.params must be precipitation parameters starting with "
                "'TOT_PREC' (e.g. TOT_PREC1, TOT_PREC6, or bare TOT_PREC for "
                "cumulative-from-start); SAL is defined for precipitation only. "
                f"Invalid: {bad}."
            )
        return v

    model_config = {"extra": "forbid"}


class DomainConfig(BaseModel):
    """A custom map domain defined by name, extent, and projection."""

    name: str = Field(..., description="Name for the custom domain (used as wildcard).")
    extent: List[float] | None = Field(
        None,
        description="Geographic extent as [lon_min, lon_max, lat_min, lat_max] in PlateCarree coordinates. None means full globe.",
    )
    projection: str = Field(
        "orthographic",
        description="Projection name (must be a key in plotting._PROJECTIONS, e.g. 'orthographic').",
    )
    rotate: bool = Field(
        False,
        description=(
            "Rotate the viewpoint across animation frames as lead time advances. "
            "Only valid for full-globe domains (extent: null)."
        ),
    )
    hours_per_revolution: float = Field(
        96.0,
        gt=0,
        description="Simulated lead-time hours for one full 360° rotation, when rotate is enabled.",
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _rotate_requires_globe(self):
        if self.rotate and self.extent is not None:
            raise ValueError(
                "rotate: true is only valid for full-globe domains (extent: null)."
            )
        return self


class MeteogramConfig(BaseModel):
    """Configuration for meteogram generation."""

    enabled: bool = Field(
        default=True,
        description="Whether to generate meteograms (time series plots at stations).",
    )
    stations: List[str] = Field(
        default=["GVE", "KLO", "LUG"],
        description="List of PeakWeather station IDs to generate meteograms for.",
    )


class AnimationsConfig(BaseModel):
    """Configuration for animation generation."""

    enabled: bool = Field(
        default=True,
        description="Whether to generate forecast animations (GIFs per param and region).",
    )
    domains: List[str | DomainConfig] = Field(
        default=["globe", "europe", "switzerland"],
        description=(
            "Domains to generate animations for. Each entry is either a named domain "
            "(e.g. 'globe', 'europe', 'switzerland') defined in plotting.DOMAINS, "
            "or a custom domain dict with 'name', optional 'extent' "
            "[lon_min, lon_max, lat_min, lat_max], and optional 'projection'."
        ),
    )
    frames_per_second: float = Field(
        default=2.0,
        gt=0,
        description="Frames per second for the output GIF animation.",
    )


class ComparisonsConfig(BaseModel):
    """Configuration for side-by-side map comparisons of truth, runs and baselines."""

    enabled: bool = Field(
        default=False,
        description=(
            "Whether to generate side-by-side maps: one figure per init time, lead "
            "time, parameter and domain, with a panel for the truth (if gridded), "
            "each run and each selected baseline."
        ),
    )
    truth: bool = Field(
        default=True,
        description=(
            "Whether to include a truth panel. Ignored for station truth "
            "(jretrievedwh), which cannot be drawn as a map."
        ),
    )
    baselines: List[str] = Field(
        default_factory=list,
        description="Labels of the baselines to add as panels.",
    )
    domains: List[str | DomainConfig] = Field(
        default=["alps"],
        description=(
            "Domains to plot. Same format as `animations.domains`: a named domain "
            "defined in plotting.DOMAINS or a custom domain dict."
        ),
    )
    lead_times: List[int] = Field(
        default=[24],
        description=(
            "Lead times (hours) to plot. A run or baseline without data at a lead "
            "time is shown as an empty panel."
        ),
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _enabled_requires_a_reference(self):
        if self.enabled and not (self.truth or self.baselines):
            raise ValueError(
                "comparisons need something to compare the runs with: enable "
                "`truth` or list `baselines`."
            )
        return self


class ScorecardConfig(BaseModel):
    """Configuration for a single named scorecard."""

    baseline: str = Field(
        ...,
        description=(
            "Label of the reference to compare against: a baseline or a forecaster/"
            "temporal downscaler run in `runs`. A run is not scored against itself."
        ),
    )
    lead_times: str = Field(
        ...,
        description="Lead-time range as start/stop/step (hours).",
    )
    stratification: str = Field(
        ...,
        description="Dimension to use as scorecard columns (e.g. 'region').",
    )
    variables: List[str] = Field(
        ...,
        description=(
            "Variables and metrics as scorecard rows (VAR:M1,M2 format). "
            "An empty list [] is accepted by the schema but falls back to a "
            "hard-coded RMSE-only set (U_10M, V_10M, T_2M, PMSL, TD_2M, TOT_PREC). "
            "Omit ':...' after a variable name to include all available metrics for it. "
            "Variables without data are shown as empty rows."
        ),
    )

    model_config = {"extra": "forbid"}


class ExperimentScorecardConfig(BaseModel):
    """Top-level scorecard block: a single enabled flag plus named scorecard sections."""

    enabled: bool = Field(
        default=True,
        description="Whether to generate scorecards.",
    )
    sections: Dict[str, ScorecardConfig] = Field(
        default_factory=dict,
        description="Named scorecard configurations (e.g. nowcasting, short_range, medium_range).",
    )

    model_config = {"extra": "forbid"}


class SpectraConfig(BaseModel):
    """Configuration for power-spectra QC plots in the experiment pipeline."""

    enabled: bool = Field(
        default=False,
        description="Whether to compute and plot power spectra.",
    )
    method: Literal["dct", "fft"] = Field(
        default="dct",
        description="Spectral method: 'dct' (default, recommended for LAM) or 'fft'.",
    )
    lead_times: List[int] = Field(
        default_factory=list,
        description="Representative lead times (hours) at which to compute spectra.",
    )
    variables: List[str] = Field(
        default=["T_2M", "WIND_KE", "TOT_PREC1"],
        description=(
            "Spectra variables: any parameter the forecast and truth loaders provide "
            "(e.g. T_2M, SP_10M, TOT_PREC1), plus WIND_KE, the kinetic energy from "
            "U_10M and V_10M. TOT_PREC1 needs hourly output steps: runs with coarser "
            "steps (e.g. 6h) must use TOT_PREC6 instead."
        ),
    )
    init_hours: Optional[List[int]] = Field(
        default=None,
        min_length=1,
        description="Optional subset of init hours to average over. None = all.",
    )

    @field_validator("variables")
    @classmethod
    def validate_variables(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError(
                "`variables` must list at least one variable when spectra is configured."
            )
        return v

    @model_validator(mode="after")
    def check_enabled_requirements(self):
        if self.enabled and not self.lead_times:
            raise ValueError(
                "experiment.spectra.enabled is true but `lead_times` is empty; "
                "specify at least one lead time (hours)."
            )
        return self

    model_config = {"extra": "forbid"}


class ShowcaseConfig(BaseModel):
    """Configuration for the showcase workflow."""

    params: List[str] = Field(
        default=["T_2M", "SP_10M"],
        description="List of parameters to generate animations and meteograms for.",
    )
    meteograms: MeteogramConfig = Field(
        default_factory=MeteogramConfig,
        description="Configuration for meteogram generation.",
    )
    animations: AnimationsConfig = Field(
        default_factory=AnimationsConfig,
        description="Configuration for animation generation.",
    )
    comparisons: ComparisonsConfig = Field(
        default_factory=ComparisonsConfig,
        description="Configuration for side-by-side map comparisons.",
    )


class PublicationLeadtimesConfig(BaseModel):
    """Configuration for the publication lead-time figure."""

    enabled: bool = Field(
        default=False,
        description="Whether to generate the lead-time score figures.",
    )

    model_config = {"extra": "forbid"}


class PublicationMeteogramConfig(BaseModel):
    """Case selection for the publication meteogram figure."""

    enabled: bool = Field(
        default=False,
        description="Whether to generate the publication meteogram figure.",
    )
    init_time: str = Field(
        ...,
        pattern=r"^\d{12}$",
        description="Initialisation time (YYYYMMDDHHMM) of the case to plot.",
    )
    station: str = Field(
        ...,
        min_length=1,
        description="PeakWeather station ID to plot (e.g. KLO, GVE, LUG).",
    )
    params: List[str] = Field(
        default=["T_2M", "TOT_PREC", "SP_10M", "DD_10M"],
        min_length=1,
        description="Display parameters (one panel each); SP_10M/DD_10M are derived.",
    )

    model_config = {"extra": "forbid"}


class PublicationScoremapsConfig(BaseModel):
    """Configuration for the publication scoremap figures."""

    enabled: bool = Field(
        default=False,
        description="Whether to generate the publication scoremap figures.",
    )
    steps: Optional[List[int]] = Field(
        default=None,
        description=(
            "Lead times in hours to produce one scoremap figure each. "
            "Defaults to experiment.scoremaps.leadtimes when omitted."
        ),
    )
    params: List[str] = Field(
        default=["T_2M", "SP_10M"],
        description="Parameters to show as rows in the scoremap panel.",
    )
    scores: List[str] = Field(
        default=["MSE_SKILL", "BIAS_CONTRIB"],
        description="Score columns to show in the scoremap panel.",
    )
    baseline_label: str = Field(
        default="ICON-CH1-CTRL",
        description="Label of the baseline run to compare against.",
    )
    season: str = Field(
        default="all",
        description="Season filter passed to the scoremap script.",
    )
    region: str = Field(
        default="switzerland",
        description="Geographic region for the scoremap plot.",
    )

    model_config = {"extra": "forbid"}


class PublicationScorecardsConfig(BaseModel):
    """Publication scorecard figures — sections are taken from experiment.scorecards."""

    enabled: bool = Field(
        default=False,
        description="Whether to generate publication scorecard figures.",
    )

    model_config = {"extra": "forbid"}


class PublicationTeaserConfig(BaseModel):
    """Case selection and styling for the publication teaser ('hero') figure."""

    enabled: bool = Field(
        default=False,
        description="Whether to generate the publication teaser figure.",
    )
    init_time: str = Field(
        ...,
        pattern=r"^\d{12}$",
        description="Initialisation time (YYYYMMDDHHMM) of the case to plot.",
    )
    leadtime: int = Field(
        default=24,
        ge=0,
        description="Lead time in hours for the plotted forecast frame.",
    )
    dark: bool = Field(
        default=False,
        description="Dark variant: black background, white text/ticks, glow.",
    )
    grid: Optional[str] = Field(
        default=None,
        description="ICON grid file for the true-mesh (tripcolor) zoom. "
        "Falls back to a Delaunay mesh when omitted.",
    )

    model_config = {"extra": "forbid"}


class PublicationConfig(BaseModel):
    """Configuration for the publication workflow."""

    leadtimes: Optional[PublicationLeadtimesConfig] = Field(
        default=None,
        description="Lead-time score figure settings (omit to skip).",
    )
    meteogram: Optional[PublicationMeteogramConfig] = Field(
        default=None,
        description="Publication meteogram case selection (omit to skip).",
    )
    scoremaps: Optional[PublicationScoremapsConfig] = Field(
        default=None,
        description="Publication scoremap figure settings (omit to skip). "
        "Requires a gridded (zarr) truth source.",
    )
    scorecards: Optional[PublicationScorecardsConfig] = Field(
        default=None,
        description="Publication scorecard figures (omit to skip).",
    )
    teaser: Optional[PublicationTeaserConfig] = Field(
        default=None,
        description="Publication teaser (hero) figure settings (omit to skip).",
    )

    model_config = {"extra": "forbid"}


class Locations(BaseModel):
    """Locations of data and services used in the workflow."""

    output_root: Path = Field(..., description="Root directory for all output files.")


class Stratification(BaseModel):
    """Stratification settings for the analysis."""

    regions: List[Union[str, Dict[str, List[float]]]] = Field(
        default_factory=list,
        description=(
            "List of region specs for spatial stratification. At least one region is required. "
            f"String entries are either predefined region names ({list(PREDEFINED_REGIONS)}) or "
            "shapefile names resolved against 'root'. Predefined names take precedence over shapefiles. "
            "Dict entries map a custom region name to a bounding box [lon_min, lon_max, lat_min, lat_max]. "
            "The first entry is the domain region used by the dashboard when region stratification is not active."
        ),
    )
    root: Optional[str] = Field(
        None,
        description="Root directory where the region shapefiles are stored. Required when regions contains string entries.",
    )

    @field_validator("regions")
    @classmethod
    def validate_regions(
        cls, v: List[Union[str, Dict[str, List[float]]]]
    ) -> List[Union[str, Dict[str, List[float]]]]:
        if not v:
            raise ValueError(
                "At least one region must be specified. "
                f"Add a domain region as the first entry, e.g. a predefined name "
                f"({list(PREDEFINED_REGIONS)}), a custom bbox dict, or a shapefile name."
            )
        for entry in v:
            if isinstance(entry, dict):
                if len(entry) != 1:
                    raise ValueError(
                        f"Each bbox region dict must have exactly one key, got: {list(entry.keys())}"
                    )
                name, bbox = next(iter(entry.items()))
                if len(bbox) != 4:
                    raise ValueError(
                        f"Bbox for region '{name}' must have exactly 4 values [lon_min, lon_max, lat_min, lat_max], got {len(bbox)}."
                    )
        return v


class Dashboard(BaseModel):
    """Settings for the dashboard"""

    stratification: List[str] = Field(
        ...,
        description="Stratifications to include in the dashboard (any of season, region, init_hour)",
    )


class ExperimentConfig(BaseModel):
    """Configuration for the experiment workflow outputs."""

    stratification: Stratification = Field(
        ...,
        description="Spatial stratification settings for the analysis.",
    )
    params: List[str] = Field(
        default=["T_2M", "TD_2M", "SP_10M", "PS", "PMSL", "TOT_PREC6"],
        description=(
            "List of parameters to compute verification metrics for. With INCA truth, "
            "parameters INCA does not provide are skipped. Upper-air parameters on "
            "pressure levels are named <VAR>_<hPa> (T_850, U_500, V_500, QV_700, "
            "FI_500), as are the diagnostics derived from them on the same level: "
            "SP (wind speed), DD (wind direction), RELHUM (relative humidity, mixed "
            "phase), TD (dew point), GH (geopotential height) and THETAE (equivalent "
            "potential temperature). Points where the level is below ground "
            "in the truth are left out, and <param>.n_points in the results gives "
            "the number of points scored. ICON baselines provide 500, 700 and 850 hPa."
        ),
    )
    thresholds: Dict[str, Dict[str, List[float]]] = Field(
        default_factory=dict,
        description=(
            "Dictionary mapping parameter names to threshold dicts. "
            "Each dict maps operator keys (gt, ge, lt, le, eq, ne) to lists of threshold values."
        ),
    )
    dashboard: Dashboard = Field(
        ...,
        description="Settings for the experiment dashboard.",
    )
    station_holdout: Optional[List[str]] = Field(
        default=None,
        description=(
            "List of holdout station nat_abbr. When set, adds a 'station_group' "
            "dimension (all/holdout/holdin) to verification metrics for all models "
            "and baselines. The workflow writes the list to a CSV file and stages it "
            "as holdout_stations.csv in the working directory of every inference run "
            "whose config references that file."
        ),
    )
    score_on_common_points: List[str] = Field(
        default_factory=list,
        description=(
            "Parameters scored only at the points where every participant has a "
            "value, per reference time and lead time (e.g. HZEROCL, SNOWLMT and "
            "CIN_MU, which ICON leaves undefined at part of the domain). All "
            "participants and the truth are then scored on the same points. The "
            "scores of these parameters depend on the set of participants."
        ),
    )
    scorecards: Optional[ExperimentScorecardConfig] = Field(
        default=None,
        description="Scorecard generation configuration. Omit or set enabled: false to disable.",
    )
    scoremaps: Optional[ScoreMapsConfig] = Field(
        default=None,
        description="Score map plot configuration. Omit or set enabled: false to disable.",
    )
    spectra: SpectraConfig = Field(
        default_factory=SpectraConfig,
        description=(
            "Power-spectra QC configuration. Disabled by default. Spectra need every "
            "participant and the truth on the ICON-CH1 or ICON-CH2 native grid: INCA "
            "baselines, INCA truth and station (jretrievedwh) truth are not supported."
        ),
    )
    sal: Optional[SalConfig] = Field(
        default=None,
        description="SAL precipitation verification. Omit or set enabled: false to disable.",
    )

    @field_validator("station_holdout")
    @classmethod
    def validate_station_holdout(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is None:
            return v
        if not v:
            raise ValueError("station_holdout must not be empty; omit it instead.")
        duplicates = sorted({s for s in v if v.count(s) > 1})
        if duplicates:
            raise ValueError(f"station_holdout has duplicate stations: {duplicates}")
        return v

    @model_validator(mode="after")
    def validate_score_on_common_points(self) -> "ExperimentConfig":
        unknown = sorted(set(self.score_on_common_points) - set(self.params))
        if unknown:
            raise ValueError(
                f"score_on_common_points parameters {unknown} are not in experiment.params."
            )
        return self

    @field_validator("thresholds")
    @classmethod
    def validate_threshold_operators(
        cls, v: Dict[str, Dict[str, List[float]]]
    ) -> Dict[str, Dict[str, List[float]]]:
        _VALID_OPS = {"gt", "ge", "lt", "le", "eq", "ne"}
        for param, op_dict in v.items():
            invalid = set(op_dict) - _VALID_OPS
            if invalid:
                raise ValueError(
                    f"Invalid operator key(s) {invalid!r} for parameter '{param}'. "
                    f"Must be one of {_VALID_OPS}."
                )
        return v


class DefaultResources(BaseModel):
    """Default resource settings for job execution."""

    slurm_partition: str = Field(..., description="SLURM partition to use.")
    cpus_per_task: int = Field(..., ge=1, description="Number of CPUs per task.")
    mem_mb_per_cpu: int = Field(..., ge=1, description="Memory per CPU in MB.")
    runtime: str = Field(..., description="Maximum runtime, e.g. '1h'.")
    slurm_account: str | None = Field(None, description="SLURM account to charge.")
    gpus: int | None = Field(
        None, ge=0, description="Default GPU count per job (0 for non-GPU jobs)."
    )

    def parsable(self) -> list[str]:
        """Convert the default resources to a string of key=value pairs."""
        return [
            f"{key}={value}"
            for key, value in self.model_dump().items()
            if value is not None
        ]


class GlobalResources(BaseModel):
    """
    Define resource limits that apply across all submissions.

    This model is intended to specify global constraints, such as
    the maximum number of GPUs that can be allocated in parallel,
    regardless of individual job settings.
    """

    gpus: int = Field(
        ...,
        ge=1,
        description=(
            "Maximum number of GPUs that may be used concurrently "
            "across all submissions."
        ),
    )

    def parsable(self) -> str:
        """Convert the global resources to a string of key=value pairs."""
        return [f"{key}={value}" for key, value in self.model_dump().items()]


class Profile(BaseModel):
    """Workflow execution profile."""

    executor: str = Field(..., description="Job executor, e.g. 'slurm'.")
    global_resources: GlobalResources
    default_resources: DefaultResources
    jobs: int = Field(..., ge=1, description="Maximum number of parallel jobs.")
    batch_rules: Dict[str, int] = Field(
        default_factory=dict,
        description="Define batches of the same rule that shall be executed within one job submission.",
    )

    def parsable(self) -> Dict[str, str]:
        """Convert the profile to a dictionary of command-line arguments."""
        out = []
        out += ["--executor", self.executor]
        out += ["--resources"] + self.global_resources.parsable()
        out += ["--default-resources"] + self.default_resources.parsable()
        out += ["--jobs", str(self.jobs)]

        # Add rule grouping options if specified
        if self.batch_rules:
            # Groups: rule=rule
            groups = [f"{rule}={rule}" for rule in self.batch_rules.keys()]
            # Group components: rule=<n>
            components = [f"{rule}={n}" for rule, n in self.batch_rules.items()]
            out += ["--groups"] + groups
            out += ["--group-components"] + components
        return out


class MecConfig(BaseModel):
    """Paths to input observation files for the MEC verification step."""

    ekf_root: str = Field(
        ...,
        description="Root directory for EKF SYNOP files. Files are expected at {ekf_root}/{YYYYMM}/ekfSYNOP_{init}00.nc.",
    )
    mon_synop_root: str = Field(
        ...,
        description="Root directory for monSYNOP files. Files are expected at {mon_synop_root}/{YYYYMMDDH}/monSYNOP.nc.",
    )
    ver_synop_root: str = Field(
        ...,
        description="Root directory for reference verSYNOP files. Files are expected at {ver_synop_root}/verSYNOP_{init}00.nc.",
    )

    model_config = {"extra": "forbid"}


class Ffv2Config(BaseModel):
    """Configuration for the FFV2 scoring pipeline."""

    experiment_ids: str = Field(
        ...,
        description="Comma-separated experiment IDs passed to FFV2.",
    )
    veri_ens_member: str = Field(
        ...,
        description="Comma-separated ensemble member indices passed to FFV2, one per experiment ID (typically -1 for deterministic runs).",
    )
    catthresholds: dict[str, list[float]] = Field(
        ...,
        description="Per-variable categorical thresholds for FFV2, mapping FFV2 variable names to lists of threshold values.",
    )
    pecthresholds: dict[str, dict[str, float]] = Field(
        ...,
        description="Per-variable PEC thresholds for FFV2, mapping FFV2 variable names to a dict with exactly one 'lower' and one 'upper' value.",
    )
    experiment_description: str = Field(
        ...,
        description="Short description of the experiment for FFV2 output files.",
    )
    file_description: str = Field(
        ...,
        description="File description string used in FFV2 output file naming.",
    )
    domain_table: str = Field(
        ...,
        description="Path to the domain table file (polygon) used by FFV2.",
    )
    blacklists: str = Field(
        ...,
        description="Path to the blacklist directory used by FFV2.",
    )

    @field_validator("veri_ens_member", mode="before")
    @classmethod
    def coerce_veri_ens_member_to_str(cls, v):
        return str(v)

    @field_validator("pecthresholds")
    @classmethod
    def validate_pecthresholds(cls, v):
        for var, bounds in v.items():
            invalid = set(bounds) - {"lower", "upper"}
            if invalid:
                raise ValueError(
                    f"pecthresholds[{var!r}] contains invalid keys {invalid}; only 'lower' and 'upper' are allowed."
                )
            if not bounds:
                raise ValueError(
                    f"pecthresholds[{var!r}] must have at least one of 'lower' or 'upper'."
                )
        return v

    model_config = {"extra": "forbid"}


class ConfigModel(BaseModel):
    """Top-level configuration."""

    description: str = Field(
        ...,
        description="Description of the experiment, e.g. 'Hindcast of the 2023 season.'",
    )
    config_label: str | None = Field(
        None,
        description="Optional label for the experiment that will be used in the experiment directory name. Defaults to the config file name if not provided.",
    )
    dates: Dates | ExplicitDates
    runs: List[ForecasterItem | TemporalDownscalerItem | BaselineItem] = Field(
        ...,
        description="List of experiment participants, including forecaster/temporal downscaler ML runs and baselines.",
    )
    truth: TruthConfig | None
    lapse_rate_correction: bool = Field(
        default=True,
        description="Apply lapse-rate correction to T_2M (0.0065 K/m) and PS (11.5 Pa/m).",
    )
    experiment: ExperimentConfig | None = Field(
        None,
        description="Settings for the experiment workflow outputs. Required when running `evalml experiment`.",
    )
    locations: Locations
    profile: Profile
    showcase: ShowcaseConfig = Field(
        default_factory=ShowcaseConfig,
        description="Settings for the showcase workflow.",
    )
    publication: PublicationConfig = Field(
        default_factory=PublicationConfig,
        description="Settings for the publication workflow.",
    )
    mec: MecConfig | None = Field(
        None,
        description="Input observation paths for the MEC verification step. Required when running with --mec.",
    )
    ffv2: Ffv2Config | None = Field(
        None,
        description="Configuration for the FFV2 scoring pipeline. Required when running with --ffv2.",
    )

    @model_validator(mode="after")
    def validate_leadtimes_producible(self) -> "ConfigModel":
        """Reject scoremaps/sal/spectra lead times not produced by every participant."""
        if self.experiment is None:
            return self
        # (section, config, name of its lead-time field)
        for label, cfg, field in (
            ("scoremaps", self.experiment.scoremaps, "leadtimes"),
            ("sal", self.experiment.sal, "leadtimes"),
            ("spectra", self.experiment.spectra, "lead_times"),
        ):
            if cfg is None or not cfg.enabled:
                continue
            selected = getattr(cfg, "participants", None)
            for item in self.runs:
                entry = getattr(item, next(iter(type(item).model_fields)))
                if selected is not None and entry.label not in selected:
                    continue
                steps = entry.steps
                start, end, step = map(int, steps.split("/"))
                leadtimes = getattr(cfg, field)
                unsupported = set(leadtimes) - set(range(start, end + 1, step))
                if unsupported:
                    raise ValueError(
                        f"{label}.{field} contains {sorted(unsupported)} h which are not "
                        f"produced by participant with steps '{steps}'."
                    )
        return self

    @model_validator(mode="after")
    def validate_scoremap_participants(self) -> "ConfigModel":
        sm = self.experiment.scoremaps if self.experiment else None
        if sm is None or not sm.enabled or sm.participants is None:
            return self
        labels = [
            getattr(item, next(iter(type(item).model_fields))).label
            for item in self.runs
        ]
        unknown = [p for p in sm.participants if p not in labels]
        if unknown:
            raise ValueError(
                f"scoremaps.participants {unknown} do not match the label of any "
                f"entry in `runs`: {labels}"
            )
        return self

    @model_validator(mode="after")
    def validate_spectra_sources(self) -> "ConfigModel":
        """Reject spectra participants or truth that are not on an ICON native grid.

        The detection mirrors ``data_input.is_inca_archive`` and
        ``data_input.truth_type``, which are not imported here to keep the config
        module light.
        """
        if self.experiment is None or not self.experiment.spectra.enabled:
            return self
        unsupported = []
        for item in self.runs:
            if (
                isinstance(item, BaselineItem)
                and "INCA" in Path(item.baseline.root).parts
            ):
                unsupported.append(f"baseline {item.baseline.label!r} (INCA)")
        if self.truth is not None:
            root = self.truth.root
            if Path(root).suffix != ".zarr":
                if "jretrieve" in root:
                    unsupported.append(
                        f"truth {self.truth.label!r} (station observations)"
                    )
                elif "INCA" in Path(root).parts:
                    unsupported.append(f"truth {self.truth.label!r} (INCA)")
        if unsupported:
            raise ValueError(
                "experiment.spectra needs every participant and the truth on the "
                "ICON-CH1 or ICON-CH2 native grid; not supported: "
                + ", ".join(unsupported)
                + ". Disable spectra or remove these sources."
            )
        return self

    @model_validator(mode="after")
    def validate_unique_labels(self) -> "ConfigModel":
        """Reject a label shared by different runs or baselines.

        Results are keyed by label, so a repeated label would merge or overwrite
        participants. The inline forecaster of a temporal downscaler is included;
        an entry repeated with the same configuration is the same run and is
        allowed.
        """
        configs_by_label: dict[str, list[dict]] = {}
        for item in self.runs:
            cfg = getattr(item, next(iter(type(item).model_fields)))
            entries = [cfg]
            if isinstance(cfg, TemporalDownscalerConfig) and cfg.forecaster:
                entries.append(cfg.forecaster)
            for entry in entries:
                if entry.label is None:
                    continue
                configs = configs_by_label.setdefault(entry.label, [])
                dump = entry.model_dump()
                if dump not in configs:
                    configs.append(dump)
        duplicates = sorted(
            label for label, configs in configs_by_label.items() if len(configs) > 1
        )
        if duplicates:
            raise ValueError(
                f"Labels must be unique across `runs`; used by several runs or "
                f"baselines: {duplicates}"
            )
        return self

    @model_validator(mode="after")
    def validate_scorecard_references(self) -> "ConfigModel":
        sc = self.experiment.scorecards if self.experiment else None
        if sc is None or not sc.enabled:
            return self
        labels = [
            getattr(item, next(iter(type(item).model_fields))).label
            for item in self.runs
        ]
        for name, section in sc.sections.items():
            if section.baseline not in labels:
                raise ValueError(
                    f"scorecards.sections.{name}.baseline {section.baseline!r} does "
                    f"not match the label of any entry in `runs`: {labels}"
                )
            if labels.count(section.baseline) > 1:
                raise ValueError(
                    f"scorecards.sections.{name}.baseline {section.baseline!r} is "
                    f"ambiguous: several entries in `runs` use this label."
                )
        return self

    @model_validator(mode="after")
    def validate_comparison_baselines(self) -> "ConfigModel":
        labels = [
            item.baseline.label for item in self.runs if isinstance(item, BaselineItem)
        ]
        unknown = [b for b in self.showcase.comparisons.baselines if b not in labels]
        if unknown:
            raise ValueError(
                f"showcase.comparisons.baselines {unknown} do not match the label of "
                f"any baseline in `runs`: {labels}"
            )
        return self

    def _enumerated_init_times(self) -> set[str]:
        """All initialisation times as YYYYMMDDHHMM strings (post-blacklist)."""
        fmt_in = "%Y-%m-%dT%H:%M"
        fmt_out = "%Y%m%d%H%M"
        if isinstance(self.dates, ExplicitDates):
            return {
                datetime.strptime(t, fmt_in).strftime(fmt_out) for t in self.dates.root
            }
        start = datetime.strptime(self.dates.start, fmt_in)
        end = datetime.strptime(self.dates.end, fmt_in)
        magnitude, unit = int(self.dates.frequency[:-1]), self.dates.frequency[-1]
        freq = timedelta(days=magnitude) if unit == "d" else timedelta(hours=magnitude)
        blacklist = {datetime.strptime(t, fmt_in) for t in self.dates.blacklist}
        out: set[str] = set()
        t = start
        while t <= end:
            if t not in blacklist:
                out.add(t.strftime(fmt_out))
            t += freq
        return out

    @model_validator(mode="after")
    def validate_publication(self) -> "ConfigModel":
        """Coherence checks for the publication workflow (only when enabled).

        Catches config mistakes that would otherwise surface as cryptic Snakemake
        graph-expansion errors: a meteogram case outside the date range, scoremaps
        against a non-gridded truth, an unknown baseline label, or a lead time that
        no participant produces.
        """
        from evalml.resolution import leadtime_producible

        pub = self.publication
        if pub is None:
            return self

        # Split runs into candidate runs (forecaster/temporal_downscaler) and baselines.
        candidate_steps: list[str] = []
        baseline_steps: dict[str, str] = {}
        for item in self.runs:
            field = next(iter(item.model_fields))
            inner = getattr(item, field)
            if field == "baseline":
                baseline_steps[inner.label] = inner.steps
            else:
                candidate_steps.append(inner.steps)

        # (c) meteogram init_time must be one of the configured initialisation times.
        if pub.meteogram is not None and pub.meteogram.enabled:
            valid_init = self._enumerated_init_times()
            if pub.meteogram.init_time not in valid_init:
                raise ValueError(
                    f"publication.meteogram.init_time {pub.meteogram.init_time!r} is not "
                    f"in the configured initialisation times (check `dates`)."
                )

        sm = pub.scoremaps
        if sm is not None and sm.enabled:
            # (a) scoremaps need a gridded (zarr) truth, not station/jretrieve obs.
            if self.truth is None or "jretrieve" in str(self.truth.root):
                truth_label = self.truth.label if self.truth else "<none>"
                raise ValueError(
                    f"publication.scoremaps requires a gridded (zarr) truth source; "
                    f"configured truth {truth_label!r} is jretrieve/obs and has no "
                    f"spatial scoremaps."
                )
            # (d) the named baseline must exist.
            if sm.baseline_label not in baseline_steps:
                raise ValueError(
                    f"publication.scoremaps.baseline_label {sm.baseline_label!r} not found. "
                    f"Available baseline labels: {list(baseline_steps)}."
                )
            # (b) each lead time must be produced by every candidate AND the baseline.
            # Lead times come from scoremaps.steps, else experiment.scoremaps.leadtimes.
            base_steps = baseline_steps[sm.baseline_label]
            exp_sm = self.experiment.scoremaps
            leadtimes = sm.steps or (exp_sm.leadtimes if exp_sm else None) or [24]
            for leadtime in leadtimes:
                for steps in candidate_steps:
                    if not leadtime_producible(steps, leadtime):
                        raise ValueError(
                            f"publication.scoremaps leadtime {leadtime}h is not produced "
                            f"by candidate run with steps '{steps}'."
                        )
                if not leadtime_producible(base_steps, leadtime):
                    raise ValueError(
                        f"publication.scoremaps leadtime {leadtime}h is not produced by "
                        f"baseline {sm.baseline_label!r} (steps '{base_steps}')."
                    )
        return self

    model_config = {
        "extra": "forbid",  # fail on misspelled keys
        "populate_by_name": True,
    }


def generate_config_schema() -> str:
    """Generate the JSON schema for the ConfigModel."""
    return ConfigModel.model_json_schema()


# Module-level constants for use in Snakemake and elsewhere
RUN_ENV_FIELDS = RunConfig.ENV_FIELDS


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Generate the JSON schema for the evalml configuration"
    )
    parser.add_argument(
        "output", type=str, help="Path to save the generated JSON schema."
    )
    args = parser.parse_args()

    with open(args.output, "w") as f:
        json.dump(generate_config_schema(), f, indent=2)
        f.write("\n")
