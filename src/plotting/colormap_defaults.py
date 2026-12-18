"""Mapping of field names to good default plotting parameters."""

from collections import defaultdict
from matplotlib import pyplot as plt
import warnings
from .colormap_loader import load_ncl_colormap
import re

import numpy as np


def _fallback():
    warnings.warn("No colormap found for this parameter, using fallback.", UserWarning)
    return {"cmap": plt.get_cmap("viridis"), "norm": None, "units": ""}


# Field colormaps shared by derive-diagnostic fields of the same kind.
_HEIGHT_M = {
    "cmap": plt.get_cmap("viridis", 12),
    "vmin": 0,
    "vmax": 6000,
    "extend": "both",
    "units": "m",
    "levels": list(np.linspace(0, 6000, 13)),
}
_CAPE = {
    "cmap": plt.get_cmap("YlOrRd", 10),
    "vmin": 0,
    "vmax": 2000,
    "extend": "max",
    "units": "J/kg",
    "levels": [0, 10, 50, 100, 250, 500, 750, 1000, 1500, 2000],
}
_CIN = {
    "cmap": plt.get_cmap("Blues", 8),
    "vmin": 0,
    "vmax": 300,
    "extend": "max",
    "units": "J/kg",
    "levels": [0, 5, 10, 25, 50, 100, 200, 300],
}


# Sequential Reds shared by the error-magnitude scores (RMSE, MAE, STDE), which
# are all non-negative. Defined once per parameter under the generic
# "{param}.score.map" key; the score-map lookup falls back to it for any score
# without a dedicated "{param}.{score}.map" entry. To give a single score its
# own colours, add that explicit key — it takes precedence over this fallback.
_SCORE_REDS = {"cmap": plt.get_cmap("Reds", 6), "levels": [0, 0.5, 1, 1.5, 2, 2.5, 3]}
_SCORE_REDS_PA = {
    "cmap": plt.get_cmap("Reds", 7),
    "levels": [0, 50, 100, 150, 200, 250, 300, 350],
}
# Cloud cover in percent. extend="neither" relies on preprocess_field() clipping
# away from exact 0/100 (see plot_forecast_frame.py) to avoid a tricontourf bug
# on orthographic projections.
_CLOUD_COVER = {
    "cmap": plt.get_cmap("Blues_r"),
    "vmin": 0,
    "vmax": 100,
    "extend": "neither",
    "units": "%",
    "levels": list(np.linspace(0, 100, 21)),
}
_CLOUD_SCORE = {
    "cmap": plt.get_cmap("Reds", 6),
    "levels": [0, 10, 20, 30, 40, 50, 60],
    "units": "%",
}
_CLOUD_BIAS = {
    "cmap": plt.get_cmap("RdBu_r", 11),
    "levels": np.arange(start=-27.5, stop=27.6, step=5),
    "units": "%",
}
_SCORE_REDS_PRECIP = {"cmap": plt.get_cmap("Reds", 6), "levels": [0, 1, 1.5, 2, 3, 4]}


def _precip_score_map(accum_h: int) -> dict:
    """Score-map config for period-accumulated precip, levels scaled by accum_h / 2."""
    scale = accum_h / 2
    return {
        "cmap": plt.get_cmap("Reds", 6),
        "levels": [lev * scale for lev in [0, 1, 1.5, 2, 3, 4]],
        "units": "mm",
    }


def _precip_bias_map(accum_h: int) -> dict:
    """BIAS-map config for period-accumulated precip, levels scaled by accum_h / 2."""
    scale = accum_h / 2
    return {
        "cmap": plt.get_cmap("BrBG", 9),
        "levels": [lev * scale for lev in [-1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1]],
        "units": "mm",
    }


# Score maps of upper-air parameters (<VAR>_<hPa>, e.g. T_850): one entry per
# variable applies to every pressure level ("T.BIAS.map", "T.score.map"); a
# level-specific key ("QV_500.BIAS.map") takes precedence. "scale" converts the
# scores to the units of the levels (QV kg/kg -> g/kg, FI m2/s2 -> m);
# "units_label" is shown as is (earthkit-plots reduces g/kg to "dimensionless").
def _bias_map(half_width: float, step: float, units: str, **extra) -> dict:
    """Diverging RdBu_r levels from -half_width to half_width, centred on zero."""
    levels = np.round(np.arange(-half_width, half_width + step / 2, step), 10)
    return {
        "cmap": plt.get_cmap("RdBu_r", len(levels) - 1),
        "levels": levels,
        "units": units,
    } | extra


def _error_map(vmax: float, step: float, units: str, **extra) -> dict:
    """Sequential Reds levels from 0 to vmax for RMSE, MAE and STDE."""
    levels = np.round(np.arange(0, vmax + step / 2, step), 10)
    return {
        "cmap": plt.get_cmap("Reds", len(levels) - 1),
        "levels": levels,
        "units": units,
    } | extra


_G = 9.80665  # m/s2, geopotential to geopotential height
_UPPER_AIR_SCORE_MAPS = {
    **{
        f"{v}.{kind}": cfg
        for v in ("T", "TD", "THETAE")
        for kind, cfg in (
            ("BIAS.map", _bias_map(2.75, 0.5, "K")),
            ("score.map", _error_map(3, 0.5, "K")),
        )
    },
    **{
        f"{v}.{kind}": cfg
        for v in ("U", "V", "SP")
        for kind, cfg in (
            ("BIAS.map", _bias_map(2.75, 0.5, "m/s")),
            ("score.map", _error_map(6, 1, "m/s")),
        )
    },
    "GH.BIAS.map": _bias_map(11, 2, "m"),
    "GH.score.map": _error_map(20, 2.5, "m"),
    "FI.BIAS.map": _bias_map(11, 2, "m", scale=1 / _G),
    "FI.score.map": _error_map(20, 2.5, "m", scale=1 / _G),
    "RELHUM.BIAS.map": _bias_map(11, 2, "%"),
    "RELHUM.score.map": _error_map(20, 2.5, "%"),
    "DD.BIAS.map": _bias_map(27.5, 5, "°"),
    "DD.score.map": _error_map(60, 10, "°"),
    # specific humidity drops by an order of magnitude from 850 to 300 hPa
    "QV.BIAS.map": _bias_map(0.55, 0.1, "g/kg", scale=1000, units_label="g/kg"),
    "QV.score.map": _error_map(1.2, 0.2, "g/kg", scale=1000, units_label="g/kg"),
    **{
        f"QV_{lev}.{kind}": cfg
        for lev in (500, 400, 300, 250, 200)
        for kind, cfg in (
            ("BIAS.map", _bias_map(0.22, 0.04, "g/kg", scale=1000, units_label="g/kg")),
            ("score.map", _error_map(0.5, 0.1, "g/kg", scale=1000, units_label="g/kg")),
        )
    },
}


_CMAP_DEFAULTS = {
    "SP": {
        "cmap": plt.get_cmap("coolwarm", 11),
        "vmin": 800 * 100,
        "vmax": 1100 * 100,
        "extend": "both",
    },
    "TD_2M": load_ncl_colormap("t2m_29lev.ct") | {"extend": "both"},
    "T_2M": load_ncl_colormap("t2m_29lev.ct") | {"units": "degC", "extend": "both"},
    "SKT": load_ncl_colormap("t2m_29lev.ct") | {"units": "degC", "extend": "both"},
    "V_10M": load_ncl_colormap("modified_uv_17lev.ct")
    | {"units": "m/s", "extend": "both"},
    "U_10M": load_ncl_colormap("modified_uv_17lev.ct")
    | {"units": "m/s", "extend": "both"},
    "SP_10M": load_ncl_colormap("modified_uv_17lev.ct")
    | {"units": "m/s", "extend": "max"},
    # Fields of the derive-diagnostic post-processor (anemoi-plugins-meteoswiss)
    "DD_10M": {
        "cmap": plt.get_cmap("twilight", 8),
        "vmin": 0,
        "vmax": 360,
        "extend": "neither",
        "units": "degrees",
        "levels": list(np.linspace(0, 360, 9)),
    },
    "RELHUM_2M": load_ncl_colormap("RH_6lev.ct")
    | {"units": "%", "extend": "neither", "levels": list(np.linspace(0, 100, 11))},
    "TW_2M": load_ncl_colormap("t2m_29lev.ct") | {"units": "degC", "extend": "both"},
    "HZEROCL": _HEIGHT_M,
    "SNOWLMT": _HEIGHT_M,
    "CAPE_ML": _CAPE,
    "CAPE_MU": _CAPE,
    "CIN_ML": _CIN,
    "CIN_MU": _CIN,
    # ICON PTYPE, WMO code table 4.201: 0 none, 1 rain, 3 freezing rain,
    # 5 snow, 7 mixture of rain and snow, 10 hail (bounds between the codes).
    "PTYPE": {
        "extend": "neither",
        "units": "",
        "levels": [-0.5, 0.5, 2, 4, 6, 8.5, 10.5],
        "colors": ["#ffffff", "#3cbc3d", "#d62728", "#1f77b4", "#9467bd", "#ff7f0e"],
    },
    "T_850": {
        "cmap": plt.get_cmap("inferno", 11),
        "vmin": 220,
        "vmax": 310,
        "extend": "both",
    },
    "FI_850": {
        "cmap": plt.get_cmap("coolwarm", 11),
        "vmin": 8000,
        "vmax": 17000,
        "extend": "both",
    },
    "QV_925": load_ncl_colormap("RH_6lev.ct") | {"extend": "both"},
    "CLCT": _CLOUD_COVER,
    "CLCL": _CLOUD_COVER,
    "CLCM": _CLOUD_COVER,
    "CLCH": _CLOUD_COVER,
    "SSRD": {
        # tricontourf always bands regardless of "levels" being set (it falls
        # back to an auto locator with ~7 bands otherwise) — use a fine level
        # set here to approximate a smooth gradient instead. extend="max"
        # only (not "both") since preprocess_field() already clips away from
        # exact 0 — see CLCT.
        "cmap": plt.get_cmap("YlOrRd"),
        "vmin": 0,
        "vmax": 4e6,
        "extend": "max",
        "units": "J m-2",
        "levels": list(np.linspace(0, 4e6, 21)),
    },
    "TOT_PREC_1H": {
        "extend": "max",
        "colors": [
            "#ffffff",
            "#ebf6ff",
            "#d6e2ff",
            "#b5c9ff",
            "#8eb2ff",
            "#7f96ff",
            "#7285f8",
            "#6370f8",
            "#009e1e",
            "#3cbc3d",
            "#b3d16e",
            "#b9f96e",
            "#fff913",
            "#ffa309",
            "#e50000",
            "#bd0000",
            "#810000",
            "#000000",
        ],
        "vmin": 0,
        "vmax": 160,
        "units": "mm",
        "levels": [
            0,
            0.10,
            0.16,
            0.25,
            0.40,
            0.63,
            1.00,
            1.60,
            2.50,
            4.00,
            6.30,
            10.00,
            16.00,
            25.00,
            40.00,
            63.00,
            100.00,
            160.00,
        ],
    },
    "TOT_PREC_6H": {
        "extend": "max",
        "colors": [
            "#ffffff",
            "#d6e2ff",
            "#b5c9ff",
            "#8eb2ff",
            "#7f96ff",
            "#6370f7",
            "#0063ff",
            "#009696",
            "#00c633",
            "#63ff00",
            "#96ff00",
            "#c6ff33",
            "#ffff00",
            "#ffc600",
            "#ffa000",
            "#ff7c00",
            "#ff1900",
        ],
        "vmin": 0,
        "vmax": 120,
        "units": "mm",
        "levels": [
            0,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            15.0,
            20.0,
            25.0,
            30.0,
            40.0,
            50.0,
            60.0,
            70.0,
            80.0,
            100.0,
            120.0,
        ],
    },
    # Sequential Reds for error-magnitude scores (RMSE, MAE, STDE): error is
    # non-negative, larger ⇒ darker. Levels start at 0 so saturation maps
    # directly to error magnitude; discrete levels make absolute values readable
    # from the colour bar. Defined once per parameter under "{param}.score.map";
    # the lookup uses these for any score lacking a dedicated entry. The precip
    # levels are a bit on the bright side, but kept consistent with the rest.
    "U_10M.score.map": _SCORE_REDS | {"units": "m/s"},
    "V_10M.score.map": _SCORE_REDS | {"units": "m/s"},
    "SP_10M.score.map": _SCORE_REDS | {"units": "m/s"},
    "TD_2M.score.map": _SCORE_REDS | {"units": "°C"},
    "T_2M.score.map": _SCORE_REDS | {"units": "°C"},
    "SKT.score.map": _SCORE_REDS | {"units": "°C"},
    **{f"{p}.score.map": _CLOUD_SCORE for p in ("CLCT", "CLCL", "CLCM", "CLCH")},
    "PMSL.score.map": _SCORE_REDS_PA | {"units": "Pa"},
    "PS.score.map": _SCORE_REDS_PA | {"units": "Pa"},
    "TOT_PREC.score.map": _SCORE_REDS_PRECIP | {"units": "mm"},
    "TOT_PREC1.score.map": _precip_score_map(1),
    "TOT_PREC6.score.map": _precip_score_map(6),
    "TOT_PREC24.score.map": _precip_score_map(24),
    # Bias:
    # diverging colour scheme for the Bias to reflect the nature of the data (can be positive or negative, symmetric).
    # Red-Blue colour scheme for all variables except precipitation, where a Brown-Green scheme is more suggestive.
    "U_10M.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 9),
        "levels": np.arange(start=-2.25, stop=2.26, step=0.5),
    }
    | {"units": "m/s"},
    "V_10M.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 9),
        "levels": np.arange(start=-2.25, stop=2.26, step=0.5),
    }
    | {"units": "m/s"},
    "SP_10M.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 9),
        "levels": np.arange(start=-2.25, stop=2.26, step=0.5),
    }
    | {"units": "m/s"},
    "TD_2M.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 11),
        "levels": np.arange(start=-2.75, stop=2.76, step=0.5),
    }
    | {"units": "°C"},
    "T_2M.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 11),
        "levels": np.arange(start=-2.75, stop=2.76, step=0.5),
    }
    | {"units": "°C"},
    "SKT.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 11),
        "levels": np.arange(start=-2.75, stop=2.76, step=0.5),
    }
    | {"units": "°C"},
    **{f"{p}.BIAS.map": _CLOUD_BIAS for p in ("CLCT", "CLCL", "CLCM", "CLCH")},
    "PMSL.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 11),
        "levels": np.arange(start=-110, stop=111, step=20),
    }
    | {"units": "Pa"},
    "PS.BIAS.map": {
        "cmap": plt.get_cmap("RdBu_r", 11),
        "levels": np.arange(start=-110, stop=111, step=20),
    }
    | {"units": "Pa"},
    "TOT_PREC.BIAS.map": {
        "cmap": plt.get_cmap("BrBG", 9),
        "levels": [-1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1],
    }
    | {"units": "mm"},
    "TOT_PREC1.BIAS.map": _precip_bias_map(1),
    "TOT_PREC6.BIAS.map": _precip_bias_map(6),
    "TOT_PREC24.BIAS.map": _precip_bias_map(24),
    **_UPPER_AIR_SCORE_MAPS,
}

CMAP_DEFAULTS = defaultdict(_fallback, _CMAP_DEFAULTS)


_PRESSURE_LEVEL = re.compile(r"([A-Z]+)_(\d+)")


def score_map_config(param: str, score: str) -> dict | None:
    """Colour-scale config of a score map, or None if none is defined.

    Looks up, in this order, "<param>.<score>.map", "<param>.score.map" (the
    error-magnitude scores, not BIAS), and for an upper-air parameter
    (<VAR>_<hPa>) the same keys with the variable name: "<VAR>.<score>.map"
    and "<VAR>.score.map".
    """
    names = [param]
    if m := _PRESSURE_LEVEL.fullmatch(param):
        names.append(m.group(1))
    for name in names:
        keys = [f"{name}.{score}.map"]
        if score != "BIAS":
            keys.append(f"{name}.score.map")
        for key in keys:
            if key in _CMAP_DEFAULTS:
                return _CMAP_DEFAULTS[key]
    return None


def symmetric_bias_map(values: np.ndarray, n_bands: int = 11) -> dict:
    """Diverging config centred on zero, scaled to the data.

    Fallback for bias maps without a configured scale: the levels are not
    comparable between participants.
    """
    finite = np.abs(values[np.isfinite(values)])
    vmax = float(np.percentile(finite, 98)) if finite.size else 0.0
    if vmax <= 0:
        vmax = 1.0
    # round up to 1, 2 or 5 times a power of ten
    exp = np.floor(np.log10(vmax))
    vmax = min(f for f in (1, 2, 5, 10) if f * 10**exp >= vmax) * 10**exp
    return {
        "cmap": plt.get_cmap("RdBu_r", n_bands),
        "levels": np.linspace(-vmax, vmax, n_bands + 1),
    }
