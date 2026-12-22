import itertools
import logging
from argparse import ArgumentParser
from argparse import Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from verification.ensemble_report import (
    add_deterministic_crps,
    ensemble_sources,
    is_score_var,
    CRPS_NOTE,
)
from verification import decode_metric

LOG = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

plt.style.use(["classic", "seaborn-v0_8-colorblind"])
plt.rcParams.update(
    {
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "lines.linewidth": 1.5,
        "lines.markersize": 3,
        "lines.markeredgewidth": 0,
        "legend.frameon": False,
        "font.size": 12,
    }
)


def _ensure_unique_lead_time(ds: xr.Dataset) -> xr.Dataset:
    """Drop duplicate lead_time entries within a Dataset (keep first occurrence)."""
    try:
        idx = ds.get_index("step")
    except Exception:
        idx = pd.Index(ds["step"].values)
    if getattr(idx, "has_duplicates", False):
        keep = ~idx.duplicated(keep="first")
        ds = ds.isel(step=keep)
    return ds


def _select_best_sources(dfs: list[xr.Dataset]) -> list[xr.Dataset]:
    """
    If the same 'source' exists in multiple datasets, keep it only from the dataset
    that has the largest number of unique lead_time entries. Drop it from others.
    """
    # Compute unique sources per dataset
    src_sets = [set(d.source.values.tolist()) for d in dfs]
    all_sources = set().union(*src_sets)

    # Decide best provider (dataset index) for each source
    best = {}
    for s in all_sources:
        candidates = []
        for i, d in enumerate(dfs):
            if s in d.source.values:
                di = d.sel(source=s)
                try:
                    n = pd.Index(di["step"].values).unique().size
                except Exception:
                    n = len(pd.unique(di["step"].values))
                candidates.append((i, n))
        if candidates:
            best_idx, _ = max(candidates, key=lambda t: t[1])
            best[s] = best_idx

    # Drop non-best occurrences
    out = []
    for i, d in enumerate(dfs):
        drop_src = [s for s, b in best.items() if b != i and s in d.source.values]
        if drop_src:
            d = d.drop_sel(source=drop_src)
        out.append(d)
    return out


def _concat_sources(dfs: list[xr.Dataset]) -> xr.Dataset:
    """Concatenate the verification datasets of all participants along 'source'.

    Leftover '<param>.threshold' coordinates are dropped first: they exist only for
    participants that provide the parameter and would make the concatenation fail.
    """
    dfs = [d.drop_vars([c for c in d.coords if c.endswith(".threshold")]) for d in dfs]
    return xr.concat(dfs, dim="source", join="outer", coords="minimal")


def subset_df(df, **kwargs):
    mask = pd.Series([True] * len(df))
    for key, value in kwargs.items():
        if isinstance(value, (list, tuple, set)):
            mask &= df[key].isin(value)
        else:
            mask &= df[key] == value
    return df[mask]


def main(args: Namespace) -> None:
    """Main function to verify results from KENDA-1 data."""

    # remove duplicated but not identical values from analyses (rounding errors)
    dfs = [xr.open_dataset(f) for f in args.verif_files]
    # verify() always carries a station_group dim; select "all" for standard plots.
    dfs = [d.sel(station_group="all", drop=True) for d in dfs]
    # 1) Ensure each dataset has unique lead_time values
    dfs = [_ensure_unique_lead_time(d) for d in dfs]
    # 2) For sources present in multiple datasets, keep the one with most lead_times
    dfs = _select_best_sources(dfs)
    # 3) Concatenate by source; outer join to keep the union of lead_times
    ds = _concat_sources(dfs)
    from evalml.env_identity import check_labels_injective  # labels never fold two env_id/run_hash sources

    check_labels_injective([str(x) for x in ds["source"].values], args.label_map)
    ds, crps_filled = add_deterministic_crps(ds)

    # extract only  non-spatial variables to pd.DataFrame
    # (rank histograms and probability tables are not scores: drawn separately)
    nonspatial_vars = [
        d for d in ds.data_vars if "spatial" not in d and is_score_var(ds[d])
    ]
    all_df = (
        ds[nonspatial_vars].to_array("stack").to_dataframe(name="value").reset_index()
    )
    all_df[["param", "metric"]] = all_df["stack"].str.split(".", n=1, expand=True)
    all_df.drop(columns=["stack"], inplace=True)
    all_df["step"] = all_df["step"].dt.total_seconds() / 3600

    metrics = all_df["metric"].unique()
    params = all_df["param"].unique()
    seasons = all_df["season"].unique() if args.stratify else ["all"]
    regions = (
        all_df["region"].unique() if args.stratify else [all_df["region"].unique()[0]]
    )
    init_hours = (
        all_df["init_hour"].unique() if args.stratify else [-999]
    )  # numeric code to indicate all init hours

    for region, metric, param, season, init_hour in itertools.product(
        regions, metrics, params, seasons, init_hours
    ):
        LOG.info(
            f"Processing region: {region}, metric: {metric}, param: {param}, season: {season}, init_hour: {init_hour}"
        )

        def _subset_df(df):
            return subset_df(
                df,
                region=region,
                metric=metric,
                param=param,
                season=season,
                init_hour=init_hour,
            )

        sub_df = _subset_df(all_df).dropna()
        if sub_df.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))

        title = f"{metric} - {param} - {region}"
        title += f"- {season} - {init_hour}" if args.stratify else ""
        if crps_filled and metric == "CRPS":
            ax.annotate(
                CRPS_NOTE, (0.0, -0.3), xycoords="axes fraction", fontsize=9, va="top"
            )
        for source, df in sub_df.groupby("source"):
            display_label = args.label_map.get(source, source)
            df.plot(
                x="step",
                y="value",
                kind="line",
                marker="o",
                title=title,
                xlabel="Lead Time [h]",
                ylabel=decode_metric(metric),
                label=display_label,
                color="black" if "analysis" in source else None,
                ax=ax,
            )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=sub_df["source"].nunique(),
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        fn = f"{metric}_{param}"
        fn += f"_{season}_{init_hour}.png" if args.stratify else ".png"
        plt.savefig(args.output_dir / fn, bbox_inches="tight")
        plt.close(fig)

    plot_ensemble_diagnostics(ds, args)


def _counts_for_plot(
    da: xr.DataArray, source, region, keep: list[str], bins: str
) -> xr.DataArray:
    """Counts of one source at the default stratum, summed over everything but *keep*.

    The participants are concatenated with an outer join, so an ensemble of N members
    has NaN in the *bins* (``rank`` or ``n_members_yes``) above N when another ensemble
    has more members: those bins are dropped, and the counts keep the source's N + 1 bins.
    """
    da = da.sel(source=source)
    for dim, val in (("region", region), ("season", "all"), ("init_hour", -999)):
        if dim in da.dims:
            da = da.sel({dim: val}, drop=True)
    da = da.sum([d for d in da.dims if d not in keep], skipna=True, min_count=1)
    return da.dropna(bins, how="all")


def plot_ensemble_diagnostics(ds: xr.Dataset, args: Namespace) -> None:
    """Rank histograms and reliability diagrams, for ensemble participants only.

    Counts are summed over lead times, at the default region, all seasons and init hours.
    Each ensemble has its own number of members N (N + 1 ranks, probabilities k/N).
    """
    ens_sources = ensemble_sources(ds)
    if not ens_sources:
        return
    region = ds["region"].values[0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    label = lambda s: args.label_map.get(s, s)  # noqa: E731

    for name in [v for v in ds.data_vars if v.endswith(".rank_hist")]:
        param = name.rsplit(".", 1)[0]
        fig, ax = plt.subplots(figsize=(10, 6))
        n_plotted = 0
        for source in ens_sources:
            counts = _counts_for_plot(ds[name], source, region, ["rank"], "rank")
            total = float(counts.sum())
            if not total > 0:
                continue
            n_ranks = counts.sizes["rank"]
            (line,) = ax.plot(
                counts["rank"].values,
                counts.fillna(0).values / total,
                marker="o",
                label=f"{label(source)} (N={n_ranks - 1})",
            )
            # flat histogram of this ensemble: 1 / (N + 1)
            ax.axhline(1 / n_ranks, color=line.get_color(), ls="--", lw=1)
            n_plotted += 1
        if n_plotted:
            ax.set(
                title=f"Rank histogram - {param} - {region}",
                xlabel="Rank of observation among members",
                ylabel="Relative frequency",
            )
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=n_plotted)
            fig.savefig(args.output_dir / f"rank_hist_{param}.png", bbox_inches="tight")
        plt.close(fig)

    for name in [v for v in ds.data_vars if ".prob_table_" in v]:
        param, rest = name.split(".prob_table_", 1)
        fig, (ax, axc) = plt.subplots(
            2, 1, figsize=(10, 8), sharex=True, height_ratios=[3, 1]
        )
        n_plotted = 0
        for source in ens_sources:
            tab = _counts_for_plot(
                ds[name], source, region, ["n_members_yes", "obs"], "n_members_yes"
            ).fillna(0)
            n_bin = tab.sum("obs")
            if not bool(n_bin.sum() > 0):
                continue
            n_mem = tab.sizes["n_members_yes"] - 1
            freq = tab.sel(obs=1) / n_bin.where(n_bin > 0)
            prob = tab["n_members_yes"].values / n_mem
            ax.plot(prob, freq.values, marker="o", label=f"{label(source)} (N={n_mem})")
            axc.plot(prob, n_bin.values, marker="o")
            n_plotted += 1
        if n_plotted:
            ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
            ax.set(
                title=f"Reliability - {param} {decode_metric(rest)} - {region}",
                ylabel="Observed frequency",
            )
            axc.set(xlabel="Forecast probability (k/N)", ylabel="Count", yscale="log")
            ax.legend(loc="upper left")
            fig.savefig(
                args.output_dir / f"reliability_{param}_{rest}.png",
                bbox_inches="tight",
            )
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description="Verify results from KENDA-1 data.")
    parser.add_argument(
        "verif_files",
        type=Path,
        nargs="+",
        help="Paths to verification files.",
        # "--verif_files", type=Path, nargs="+", help="Paths to verification files.",
        # default = list(Path("output/data").glob("*/*/verif_aggregated.nc")), required=False
    )
    parser.add_argument(
        "--stratify",
        action="store_true",
        help="Stratify results by hour, season, and init_hour.",
        default=False,
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default="plots",
        help="Path to save the aggregated results.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="",
        help="Comma-separated source_id:display_label pairs for legend text.",
    )
    args = parser.parse_args()
    args.label_map = {}
    for pair in args.labels.split(","):
        if ":" in pair:
            sid, _, lbl = pair.partition(":")
            args.label_map[sid.strip()] = lbl.strip()
    main(args)
