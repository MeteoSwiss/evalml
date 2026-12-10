import matplotlib
import numpy as np

matplotlib.use("Agg")

from plotting import DOMAINS, MISSING_COLOR, StatePlotter  # noqa: E402


def _plot(plotter, field):
    domain = DOMAINS["switzerland"]
    fig = plotter.init_geoaxes(
        projection=domain["projection"], bbox=domain["extent"], name="switzerland"
    )
    subplot = fig.add_map(row=0, column=0)
    plotter.plot_field(subplot, field, levels=np.linspace(0, 1, 6), cmap="viridis")
    return subplot


def _grid():
    lon, lat = np.meshgrid(np.linspace(5.5, 11, 40), np.linspace(45.5, 48, 30))
    return lon.ravel(), lat.ravel()


def test_plot_field_reuses_triangulation_and_shades_missing(tmp_path):
    lon, lat = _grid()
    plotter = StatePlotter(lon, lat, tmp_path)
    field = (lon - lon.min()) / np.ptp(lon)
    hole = (np.abs(lon - 8) < 0.5) & (np.abs(lat - 46.7) < 0.3)
    field[hole] = np.nan

    subplot = _plot(plotter, field)
    _plot(plotter, field)

    # triangulation is computed once and reused for both plots
    assert len(plotter._triangulations) == 1

    # the triangles covering the NaN hole are shaded in the missing colour
    triang, _ = plotter._triangulation(subplot._crs)
    missing = ~np.isfinite(field)[triang.triangles].all(axis=1)
    assert 0 < missing.sum() < len(missing)
    shaded = [
        c
        for c in subplot.ax.collections
        if c.get_array() is not None
        and np.allclose(c.get_cmap()(0.0), matplotlib.colors.to_rgba(MISSING_COLOR))
    ]
    assert len(shaded) == 1
    assert len(shaded[0].get_array()) == missing.sum()


def test_plot_field_all_missing_draws_nothing(tmp_path):
    lon, lat = _grid()
    subplot = _plot(StatePlotter(lon, lat, tmp_path), np.full(lon.size, np.nan))
    assert not any(hasattr(c, "levels") for c in subplot.ax.collections)
