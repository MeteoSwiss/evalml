import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm


from plotting import colormap_loader, colormap_defaults


def test_load_valid_colormap(monkeypatch, tmp_path):
    file = tmp_path / "test_colormap.ct"
    file.write_text(
        "; test colormap\n3\n0 1 2\n10 20 30\n40 50 60\n70 80 90\n100 110 120\n"
    )
    monkeypatch.setattr(colormap_loader, "BASE_DIR", tmp_path)

    result = colormap_loader.load_ncl_colormap("test_colormap.ct")
    assert isinstance(result["cmap"], ListedColormap)
    assert isinstance(result["norm"], BoundaryNorm)

    cmap = result["cmap"]
    norm = result["norm"]
    bounds = result["bounds"]

    # cmap holds the n_levs-1 inner colors, under/over excluded
    assert cmap.N == 2
    assert np.allclose(cmap(0), (*[x / 255 for x in (40, 50, 60)], 1.0))
    assert np.allclose(cmap(1), (*[x / 255 for x in (70, 80, 90)], 1.0))
    # under/over are set separately
    assert np.allclose(cmap.get_under(), (*[x / 255 for x in (10, 20, 30)], 1.0))
    assert np.allclose(cmap.get_over(), (*[x / 255 for x in (100, 110, 120)], 1.0))
    # bounds
    assert np.allclose(norm.boundaries, [0, 1, 2])
    assert np.allclose(bounds, [0, 1, 2])


def test_missing_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(colormap_loader, "BASE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        colormap_loader.load_ncl_colormap("does_not_exist.ct")


def test_invalid_first_line(monkeypatch, tmp_path):
    file = tmp_path / "bad.ct"
    file.write_text("not_a_number\n")
    monkeypatch.setattr(colormap_loader, "BASE_DIR", tmp_path)
    with pytest.raises(ValueError):
        colormap_loader.load_ncl_colormap("bad.ct")


def test_wrong_bounds(monkeypatch, tmp_path):
    file = tmp_path / "bad_bounds.ct"
    file.write_text("2\n1 2 3\n10 20 30\n40 50 60\n")
    monkeypatch.setattr(colormap_loader, "BASE_DIR", tmp_path)
    with pytest.raises(ValueError):
        colormap_loader.load_ncl_colormap("bad_bounds.ct")


def test_wrong_rgb_count(monkeypatch, tmp_path):
    file = tmp_path / "bad_rgb.ct"
    file.write_text("2\n1 2\n10 20 30\n")
    monkeypatch.setattr(colormap_loader, "BASE_DIR", tmp_path)
    with pytest.raises(ValueError):
        colormap_loader.load_ncl_colormap("bad_rgb.ct")


@pytest.mark.parametrize("field, var", colormap_defaults.CMAP_DEFAULTS.items())
def test_cmap_defaults_smoke(field, var):
    """Smoke test: can we use every entry in CMAP_DEFAULTS to plot data?"""
    cmap = var.get("cmap", None)
    norm = var.get("norm", None)
    vmin = var.get("vmin", None)
    vmax = var.get("vmax", None)

    # make some synthetic data
    data = np.linspace(0, 1, 100).reshape(10, 10)

    # just try plotting
    fig, ax = plt.subplots()
    if norm is not None:
        ax.imshow(data, cmap=cmap, norm=norm)
    else:
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)

    plt.close(fig)


@pytest.mark.parametrize(
    "param, score, units, first, scale",
    [
        ("T_2M", "BIAS", "°C", -2.75, None),  # surface entries keep precedence
        ("T_850", "BIAS", "K", -2.75, None),  # variable entry for any level
        ("T_500", "RMSE", "K", 0, None),  # generic score map of the variable
        ("V_700", "BIAS", "m/s", -2.75, None),
        ("QV_850", "BIAS", "g/kg", -0.55, 1000),
        ("QV_500", "BIAS", "g/kg", -0.22, 1000),  # level-specific entry first
        ("FI_500", "MAE", "m", 0, 1 / 9.80665),
        ("DD_850", "BIAS", "°", -27.5, None),
    ],
)
def test_score_map_config(param, score, units, first, scale):
    cfg = colormap_defaults.score_map_config(param, score)
    assert cfg["units"] == units
    assert cfg["levels"][0] == pytest.approx(first)
    assert cfg.get("scale") == (pytest.approx(scale) if scale else None)
    if score == "BIAS":  # diverging, centred on zero
        np.testing.assert_allclose(cfg["levels"], -cfg["levels"][::-1], atol=1e-12)
        assert cfg["cmap"].name.startswith("RdBu_r")


def test_score_map_config_missing():
    assert colormap_defaults.score_map_config("XX_850", "BIAS") is None
    # the generic error-magnitude map (Reds) is never used for the bias
    cmaps = colormap_defaults._CMAP_DEFAULTS
    del_bias = {k: v for k, v in cmaps.items() if k != "T.BIAS.map"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(colormap_defaults, "_CMAP_DEFAULTS", del_bias)
        assert colormap_defaults.score_map_config("T_850", "BIAS") is None
        assert colormap_defaults.score_map_config("T_850", "MAE") is not None


def test_symmetric_bias_map():
    cfg = colormap_defaults.symmetric_bias_map(np.array([0.3, -1.7, 1.2, np.nan]))
    np.testing.assert_allclose(cfg["levels"][[0, -1]], [-2, 2])
    assert len(cfg["levels"]) == 12
    assert cfg["cmap"].name.startswith("RdBu_r")
    all_nan = colormap_defaults.symmetric_bias_map(np.full(3, np.nan))
    np.testing.assert_allclose(all_nan["levels"][[0, -1]], [-1, 1])
