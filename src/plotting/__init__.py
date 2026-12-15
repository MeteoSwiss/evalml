import warnings
from contextlib import contextmanager
from pathlib import Path

import cartopy.crs as ccrs
import earthkit.plots as ekp
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.tri import Triangulation

State = dict[str, np.ndarray | dict[str, np.ndarray]]

# Colour of missing values (e.g. pressure levels below ground) in field plots:
# light grey, but darker than the white band around zero of diverging scales.
MISSING_COLOR = "#cccccc"

_PROJECTIONS: dict[str, ccrs.Projection] = {
    "platecarree": ccrs.PlateCarree(),
    "orthographic": ccrs.Orthographic(central_longitude=5.0, central_latitude=45.0),
    # added some pojections to test the behaviour, can be deleted later
    "rotatedlatlon": ccrs.RotatedPole(pole_longitude=-170.0, pole_latitude=43.0),
    "azimuthalequidist": ccrs.AzimuthalEquidistant(),
}


# Mapping of region names to their geographic extent and projection
# extent [lon_min, lon_max, lat_min, lat_max] in PlateCarree coordinates
def get_projection(name: str) -> "ccrs.Projection":
    """Look up a projection by name."""
    if name not in _PROJECTIONS:
        raise ValueError(
            f"Unknown projection {name!r}. Available: {list(_PROJECTIONS)}"
        )
    return _PROJECTIONS[name]


DOMAINS = {
    "globe": {
        "extent": None,  # full globe view
        "projection": _PROJECTIONS["orthographic"],
    },
    "europe": {
        "extent": [-16.0, 25.0, 30.0, 65.0],
        "projection": _PROJECTIONS["orthographic"],
    },
    "centraleurope": {
        "extent": [-1.5, 18, 41.5, 51],
        "projection": _PROJECTIONS["orthographic"],
    },
    "icon-ch": {
        "extent": [0, 17.5, 40.5, 53.0],
        "projection": _PROJECTIONS["orthographic"],
    },
    "alps": {
        "extent": [4.5, 16.0, 43.5, 48.5],
        "projection": _PROJECTIONS["orthographic"],
    },
    "radar": {
        "extent": [3.2, 12.5, 43.6, 49.4],
        "projection": _PROJECTIONS["orthographic"],
    },
    "switzerland": {
        "extent": [5.6, 10.8, 45.0, 48.6],
        "projection": _PROJECTIONS["orthographic"],
    },
}


def resolve_region(
    region_name: str, region_cfg: dict, lead_time: int = 0
) -> tuple["ccrs.Projection", list[float] | None]:
    """Return (projection, extent) for a showcase region.

    ``region_cfg`` is one entry of the dict built by ``parse_showcase_regions``.
    A custom ``extent`` takes precedence; otherwise the named domain in
    ``DOMAINS`` is used, rotated by ``lead_time`` when ``rotate`` is set.
    """
    if region_cfg.get("extent") is not None:
        projection = get_projection(region_cfg.get("projection") or "orthographic")
        return projection, region_cfg["extent"]
    domain = DOMAINS[region_name]
    if region_cfg.get("rotate"):
        base = domain["projection"].proj4_params
        central_longitude = (
            base["lon_0"] + 360.0 * lead_time / region_cfg["hours_per_revolution"]
        ) % 360
        #  central_longitude=central_longitude, central_latitude=0.0 for zero-centered
        projection = ccrs.Orthographic(
            central_longitude=central_longitude, central_latitude=base["lat_0"]
        )
        return projection, domain["extent"]
    return domain["projection"], domain["extent"]


class StatePlotter:
    """A class to plot state fields on various DOMAINS."""

    def __init__(
        self,
        lon: np.ndarray,
        lat: np.ndarray,
        out_dir: Path,
    ):
        """Initialize the StatePlotter object.

        Latitudes and longitudes are passed during initialization so that
        the triangulation can be computed once and reused for all plots.
        The reference coordinate system of lon/lat is assumed to be PlateCarree()
        currently.

        Parameters
        ----------
        lon : np.ndarray
            The longitudes of the grid.
        lat : np.ndarray
            The latitudes of the grid.
        out_dir : Path
            The output directory to save the plots.
        """

        self.lon = lon
        self.lat = lat
        out_dir.mkdir(exist_ok=True, parents=True)
        self.out_dir = out_dir

        # Triangulations per map projection, computed on first use: the Delaunay
        # triangulation of a km-scale grid takes seconds, contouring with a
        # given triangulation does not.
        self._triangulations: dict[str, tuple[Triangulation, np.ndarray | slice]] = {}

    def init_geoaxes(
        self,
        projection: ccrs.Projection,
        bbox: list[float] | None,
        nrows: int = 1,
        ncols: int = 1,
        size: tuple[float] | None = None,
        name: str | None = None,
    ) -> ekp.Figure:
        """Initialize a figure with GeoAxes for plotting fields.

        Parameters
        ----------
        projection : cartopy.crs.Projection
            The projection used for the region.
        bbox : list[float] or None
            The bounding box [lon_min, lon_max, lat_min, lat_max] in PlateCarree coordinates.
            If None, the full projection extent is used.
        name : str, optional
            The name of the region.
        nrows : int, optional
            The number of rows in the figure, by default 1.
        ncols : int, optional
            The number of columns in the figure, by default 1.
        size : tuple
            size of the figure in inches

        Returns
        -------
        earthkit.plots.Figure
            The figure object.
        """
        if bbox is not None and len(bbox) != 4:
            raise ValueError(
                "bbox must be a list of four floats [lon_min, lon_max, lat_min, lat_max]"
            )

        ekp_fig = ekp.Figure(
            crs=projection,
            domain=bbox,
            rows=nrows,
            columns=ncols,
            size=size,
        )
        self.fig = ekp_fig
        return ekp_fig

    def plot_field(
        self,
        subplot: ekp.Map,
        field: np.ndarray,
        style: ekp.styles.Style | None = None,
        colorbar: bool = True,
        title: str | None = None,
        gridline_labels: bool = True,
        units_label: str | None = None,
        **kwargs,
    ):
        """Plot a field on a Map object.

        Parameters
        ----------
        subplot : earthkit.plots.Map
            The Map subplot object to plot on.
        field : np.ndarray
            The field to plot.
        style : ekp.styles.Style, optional
            Earthkit.plots style for the map plot.
        colorbar : bool
            Whether to plot a colorbar, by default True.
        title: str, optional
            Map subplot title.
        gridline_labels : bool
            Whether to draw lat/lon degree labels on the gridlines, by
            default True. Set to False for views whose center rotates
            between frames (e.g. a rotating globe animation), where the
            labels' varying width would otherwise make the map's position
            shift from frame to frame.
        units_label : str, optional
            Units shown on the colorbar as is, instead of the units earthkit-plots
            formats (which reduces e.g. g/kg to "dimensionless").
        kwargs : dict
            Additional keyword arguments to pass to ax.tripcolor, including cmap,
            vmin, vmax, etc.
        """

        proj = subplot._crs
        # transform data coordinates to map coordinate reference system outside
        # of the plotting function is a lot faster than letting tricontourf or
        # tripcolor handle it in general, but not sure if using earthkit
        # removed for now to simplify the workflow
        triang, mask = self._triangulation(proj)
        x, y = triang.x, triang.y
        # TODO: this is hardcoded for when the initial state has two timesteps
        # need to ditch this later
        field = field[mask]
        field = field[-1] if field.ndim == 2 else field.squeeze()
        finite = np.isfinite(field)
        # triangles with a missing vertex are left out of the contours
        missing = ~finite[triang.triangles].all(axis=1)
        # TODO: clip data to domain would make plotting faster (especially tripcolor)
        # tried using Map.domain.extract() but too memory heavy (probably uses
        # meshgrid in the background), implement clipping with e.g.
        #   points = np.column_stack((lon,lat));  mask = domain_polygon.contains_points(points)
        # would work but needs handling domain crossing dateline etc.

        # earthkit-plots (up to 1.0.4 at least) does not accept a Triangulation,
        # but passes extra kwargs on to matplotlib's tricontourf: give the
        # triangles and the mask of missing triangles there, so that matplotlib
        # neither re-triangulates the grid nor contours across missing values.
        # _plot_kwargs is overwritten to avoid earthkit-plots passing the
        # PlateCarree transform of a NumpySource.

        # Normalize style and color-related kwargs
        style_to_use, plot_kwargs = self._prepare_plot_kwargs(style, kwargs)

        # An all-NaN field (e.g. accumulations at lead 0) leaves nothing to
        # contour: only the map layers below are drawn.
        if not missing.all():
            # Temporarily suppress earthkit-plots internal source-based kwargs
            with (
                self._temporary_plot_kwargs_override(subplot),
                warnings.catch_warnings(),
            ):
                # matplotlib uses triangles and mask, yet warns they were unused
                warnings.filterwarnings(
                    "ignore", "The following kwargs were not used by contour"
                )
                # Replace NaN with the mean of finite values so that earthkit-plots
                # auto-level computation only sees valid data. Masked triangles
                # (missing=True) are not rendered regardless of their vertex values.
                z = np.where(finite, field, np.nanmean(field))
                subplot.tricontourf(
                    x=x,
                    y=y,
                    z=z,
                    triangles=triang.triangles,
                    mask=missing if missing.any() else None,
                    style=style_to_use,
                    transform=proj,
                    **plot_kwargs,
                )  # for earthkit.plots to work properly cmap and norm are needed here
            # show missing values (e.g. pressure levels below ground) in grey
            self._shade_missing(subplot, triang, missing, proj)
        # TODO: gridlines etc would be nicer to have in the init, but I didn't get
        # them to overlay the plot layer

        if gridline_labels:
            subplot.standard_layers()
        else:
            subplot.land()
            subplot.coastlines()
            subplot.borders()
            subplot.gridlines(draw_labels=False)

        if colorbar:
            subplot.legend(label=None if units_label is None else f"({units_label})")
        if title:
            subplot.title(title)

    def _prepare_plot_kwargs(
        self,
        style: ekp.styles.Style | None,
        kwargs: dict,
    ) -> tuple[ekp.styles.Style | None, dict]:
        """Return a cleaned style and plot kwargs without mutating the input."""
        plot_kwargs = dict(kwargs)

        # Discrete colors mode: if explicit 'colors' provided, drop cmap
        colors = plot_kwargs.get("colors", None)
        if colors is not None:
            plot_kwargs.pop("cmap", None)
            plot_kwargs.setdefault(
                "no_style", True
            )  # avoid interpolation being performed by earthkit-plots resulting in an error
            return style, plot_kwargs

        # Continuous mode: remove None entries so configure_style doesn't call
        # style.with_overrides(colors=None, vmin=None, ...) and wipe the style's
        # pre-configured values.
        for key in ("colors", "levels", "cmap", "norm", "vmin", "vmax"):
            if plot_kwargs.get(key) is None:
                plot_kwargs.pop(key, None)

        return style, plot_kwargs

    @staticmethod
    def _shade_missing(
        subplot: ekp.Map,
        triang: Triangulation,
        missing: np.ndarray,
        proj: ccrs.Projection,
    ) -> None:
        """Draw the triangles flagged as missing in grey."""
        if not missing.any():
            return
        # triang holds projected coordinates for orthographic maps, lon/lat else
        crs = proj if isinstance(proj, ccrs.Orthographic) else ccrs.PlateCarree()
        subplot.ax.tripcolor(
            triang.x,
            triang.y,
            triang.triangles[missing],
            facecolors=np.zeros(missing.sum()),
            cmap=ListedColormap([MISSING_COLOR]),
            edgecolors="none",
            transform=crs._as_mpl_transform(subplot.ax),
            zorder=4,  # above the field, below coastlines and borders
        )

    @contextmanager
    def _temporary_plot_kwargs_override(self, subplot: ekp.Map):
        """Temporarily override internal _plot_kwargs to avoid transform issues."""
        has_attr = hasattr(subplot, "_plot_kwargs")
        old = getattr(subplot, "_plot_kwargs", None)
        subplot._plot_kwargs = lambda source: {}
        try:
            yield
        finally:
            if has_attr:
                subplot._plot_kwargs = old
            else:
                try:
                    delattr(subplot, "_plot_kwargs")
                except Exception:
                    pass

    def _triangulation(
        self, proj: ccrs.Projection
    ) -> tuple[Triangulation, np.ndarray | slice]:
        """Return the (cached) triangulation of the grid for a map projection.

        The second element selects the grid points used by the triangulation.
        """
        orthographic = isinstance(proj, ccrs.Orthographic)
        key = proj.proj4_init if orthographic else "lonlat"
        if key not in self._triangulations:
            self._triangulations[key] = (
                self._orthographic_tri(proj)
                if orthographic
                else (Triangulation(self.lon, self.lat), slice(None, None))
            )
        return self._triangulations[key]

    def _orthographic_tri(
        self, proj: ccrs.Projection
    ) -> tuple[Triangulation, np.ndarray]:
        """Compute the triangulation for an orthographic-family projection."""
        x, y, _ = proj.transform_points(ccrs.PlateCarree(), self.lon, self.lat).T
        # Drop limb points falling just outside the projection limits (cartopy
        # shrinks them slightly below the globe radius). Contour vertices beyond
        # the limits make cartopy re-project the paths via shapely instead of
        # passing them through, which can turn a band's holes inside out and
        # paint it over the whole globe.
        x_min, x_max = proj.x_limits
        y_min, y_max = proj.y_limits
        with np.errstate(invalid="ignore"):
            mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
        return Triangulation(x[mask], y[mask]), mask
