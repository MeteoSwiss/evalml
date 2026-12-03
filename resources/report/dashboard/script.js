// ---------------------------------------------------------------------------
// Tab switching
// ---------------------------------------------------------------------------
document.querySelectorAll(".tab-link").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-link").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// ---------------------------------------------------------------------------
// Filter widgets (Choices.js)
// ---------------------------------------------------------------------------
const choicesInstances = {};

const choicesConfig = {
  searchEnabled: false,
  removeItemButton: true,
  shouldSort: false,
  itemSelectText: "",
  placeholder: false,
};

// Guard: region/season/init may be absent when stratification doesn't include them
function initChoices(id) {
  if (document.getElementById(id)) {
    choicesInstances[id] = new Choices("#" + id, choicesConfig);
    document.getElementById(id).addEventListener("change", scheduleUpdate);
  }
}

initChoices("region-select");
initChoices("season-select");
initChoices("init-select");
initChoices("station-group-select");
initChoices("source-select");
initChoices("metric-select");
initChoices("param-select");

function getSelected(id) {
  return choicesInstances[id] ? choicesInstances[id].getValue(true) : [];
}

// ---- System metrics tab ----

const sysDataEl = document.getElementById("sysmetrics-data");
const sysData = sysDataEl ? JSON.parse(sysDataEl.textContent) : [];

if (sysData.length > 0) {
  choicesInstances["sys-model-type-select"] = new Choices("#sys-model-type-select", {
    searchEnabled: false,
    removeItemButton: true,
    shouldSort: false,
    itemSelectText: "",
    placeholder: false,
  });
  document.getElementById("sys-model-type-select").addEventListener("change", updateSysChart);

  choicesInstances["sys-source-select"] = new Choices("#sys-source-select", {
    searchEnabled: false,
    removeItemButton: true,
    shouldSort: false,
    itemSelectText: "",
    placeholder: false,
  });
  document.getElementById("sys-source-select").addEventListener("change", updateSysChart);

  // Populate metric filter from the data, then initialise Choices on it
  const sysMetricEl = document.getElementById("sys-metric-select");
  [...new Set(sysData.map(d => d.metric))].sort().forEach(m => {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    opt.selected = true;
    sysMetricEl.appendChild(opt);
  });
  choicesInstances["sys-metric-select"] = new Choices("#sys-metric-select", {
    searchEnabled: false,
    removeItemButton: true,
    shouldSort: false,
    itemSelectText: "",
    placeholder: false,
  });
  document.getElementById("sys-metric-select").addEventListener("change", updateSysChart);

  // Histogram of per-forecast values: one panel per metric, one colour per
  // source / model type. Each panel is binned separately (a faceted chart would
  // bin all metrics over their joint range). Bars of different series overlap.
  sysData.forEach(d => { d.series = d.source + " (" + d.model_type + ")"; });
  const SYS_SERIES = [...new Set(sysData.map(d => d.series))].sort();
  const SYS_MAXBINS = 20;
  // Vega-Lite's default categorical palette, fixed so that the separate panels
  // and the HTML legend agree on the colours.
  const SYS_COLORS = ["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b",
                      "#eeca3b", "#b279a2", "#ff9da6", "#9d755d", "#bab0ac"];
  const sysColor = series => SYS_COLORS[SYS_SERIES.indexOf(series) % SYS_COLORS.length];

  // Round a raw bin width up to 1, 2 or 5 times a power of ten.
  function niceStep(raw) {
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * mag;
  }

  // Bins of one metric's panel, returned as [lo, hi, step].
  //  - percentages: fixed 0-100
  //  - otherwise: the data range, extended to zero if the values lie closer to
  //    zero than their spread; padded if all values are equal
  function sysBins(metric, values) {
    if (metric.endsWith("(%)")) return [0, 100, 5];
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (lo > 0 && lo < hi - lo) lo = 0;
    if (hi === lo) {
      const pad = Math.abs(hi) * 0.05 || 1;
      lo -= pad;
      hi += pad;
    }
    const step = niceStep((hi - lo) / SYS_MAXBINS);
    lo = Math.floor(lo / step) * step;
    hi = Math.max(Math.ceil(hi / step) * step, lo + step);
    return [lo, hi, step];
  }

  // Bins are computed here rather than by Vega-Lite, so each panel has its own
  // bins and x range.
  function sysPanel(metric, rows) {
    const [lo, hi, step] = sysBins(metric, rows.map(d => d.value));
    const nbins = Math.round((hi - lo) / step);
    const binned = rows.map(d => {
      const i = Math.min(Math.max(Math.floor((d.value - lo) / step), 0), nbins - 1);
      return { ...d, bin_start: lo + i * step, bin_end: lo + (i + 1) * step };
    });
    return {
      data: { values: binned },
      width: 300,
      height: 200,
      mark: { type: "bar", opacity: 0.6, binSpacing: 1 },
      encoding: {
        x: {
          field: "bin_start",
          type: "quantitative",
          bin: "binned",
          title: metric,
          scale: { domain: [lo, hi] },
        },
        x2: { field: "bin_end" },
        y: {
          aggregate: "count",
          type: "quantitative",
          title: "Number of forecasts",
          stack: null,
          axis: { tickMinStep: 1 },
        },
        color: {
          field: "series",
          type: "nominal",
          scale: { domain: SYS_SERIES, range: SYS_COLORS },
          legend: null,
        },
        tooltip: [
          { field: "series", type: "nominal", title: "Source (model type)" },
          { field: "bin_start", type: "quantitative", title: "From" },
          { field: "bin_end", type: "quantitative", title: "To" },
          { aggregate: "count", type: "quantitative", title: "Forecasts" },
        ],
      },
    };
  }

  function updateSysChart() {
    const selectedModelTypes = getSelected("sys-model-type-select");
    const selectedSources = getSelected("sys-source-select");
    const selectedMetrics = getSelected("sys-metric-select");
    const rows = sysData.filter(d =>
      (selectedModelTypes.length === 0 || selectedModelTypes.includes(d.model_type)) &&
      (selectedSources.length === 0 || selectedSources.includes(d.source)) &&
      (selectedMetrics.length === 0 || selectedMetrics.includes(d.metric))
    );
    const target = document.getElementById("sys-vis");
    const metrics = [...new Set(rows.map(d => d.metric))].sort();
    if (metrics.length === 0) {
      target.textContent = "No system metrics for the current selection.";
      return;
    }
    // One single-view chart per metric: a Vega-Lite concat view reports a 0x0
    // size, and browsers then show an empty SVG.
    target.innerHTML = "";
    const legend = document.createElement("div");
    legend.style.cssText = "display:flex; flex-wrap:wrap; gap:1rem; font-size:0.8rem; margin-bottom:0.5rem;";
    [...new Set(rows.map(d => d.series))].sort().forEach(series => {
      const item = document.createElement("span");
      const swatch = document.createElement("span");
      swatch.style.cssText = "display:inline-block; width:12px; height:12px; margin-right:4px; opacity:0.6; vertical-align:middle; background:" + sysColor(series);
      item.appendChild(swatch);
      item.appendChild(document.createTextNode(series));
      legend.appendChild(item);
    });
    target.appendChild(legend);
    const grid = document.createElement("div");
    grid.style.cssText = "display:flex; flex-wrap:wrap; gap:1rem;";
    target.appendChild(grid);

    console.log("[dashboard] system metrics: rendering " + metrics.length + " panel(s), " + rows.length + " value(s)");
    Promise.all(metrics.map(m => {
      const cell = document.createElement("div");
      grid.appendChild(cell);
      return vegaEmbed(cell, sysPanel(m, rows.filter(d => d.metric === m)), { actions: false, renderer: "svg" });
    }))
      .then(() => {
        const svg = grid.querySelector("svg");
        const r = svg ? svg.getBoundingClientRect() : null;
        console.log("[dashboard] system metrics: rendered; first panel " + (r ? Math.round(r.width) + "x" + Math.round(r.height) : "missing"));
      })
      .catch(err => {
        console.error("[dashboard] system metrics chart failed", err);
        target.textContent = "System metrics chart failed: " + err;
      });
  }

  // Render when the tab is shown: Vega does not lay out reliably in a hidden
  // (display: none) container. The generic tab handler registered above runs
  // first and makes the tab visible.
  const sysTabBtn = document.querySelector('.tab-link[data-tab="tab_sysmetrics"]');
  if (sysTabBtn) sysTabBtn.addEventListener("click", updateSysChart);
  if (document.getElementById("tab_sysmetrics").classList.contains("active")) updateSysChart();
}
// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------
(function () {
  const raw = JSON.parse(document.getElementById("verif-data").textContent);
  // Convert columnar format {columns, data} → array of objects, and add derived column
  const cols = raw.columns;
  window.DATA = raw.data.map(row => {
    const obj = {};
    for (let i = 0; i < cols.length; i++) obj[cols[i]] = row[i];
    const sgPart = obj.station_group !== "all" ? ", Group: " + obj.station_group : "";
    obj.region_season_init =
      "Region: " + obj.region + ", Season: " + obj.season + ", Init: " + obj.init_hour + sgPart;
    return obj;
  });
})();
const DATA = window.DATA;

// ---------------------------------------------------------------------------
// Shared color scale — pin all sources to consistent colors across all cells
// ---------------------------------------------------------------------------
const ALL_SOURCES = [...new Set(DATA.map(d => d.source))];

// ---------------------------------------------------------------------------
// Vega view lifecycle
// ---------------------------------------------------------------------------
const vegaViews = new Map();   // key → Vega view

function disposeView(key) {
  if (vegaViews.has(key)) {
    try { vegaViews.get(key).finalize(); } catch (e) {}
    vegaViews.delete(key);
  }
}

function cellKey(metric, param) { return metric + "\x00" + param; }

// ---------------------------------------------------------------------------
// Cell spec
// ---------------------------------------------------------------------------
function makeCellSpec(cellData) {
  return {
    data: { values: cellData },
    config: { scale: { continuousPadding: 1 } },
    params: [{
      name: "xZoom",
      select: { type: "interval", encodings: ["x"], zoom: "wheel[!event.shiftKey]" },
      bind: "scales",
    }],
    transform: [{ filter: { param: "xZoom" } }],
    mark: { type: "line", point: { size: 40 } },
    width: 280,
    height: 160,
    encoding: {
      x: {
        field: "step",
        type: "quantitative",
        title: "Lead time (h)",
      },
      y: {
        field: "value",
        type: "quantitative",
        scale: { zero: false },
        title: null,
      },
      color: {
        field: "source",
        type: "nominal",
        scale: { domain: ALL_SOURCES },
        legend: null,
      },
      shape: {
        field: "region_season_init",
        type: "nominal",
        legend: null,
      },
      strokeDash: {
        field: "region_season_init",
        type: "nominal",
        legend: null,
      },
      tooltip: [
        { field: "source",            type: "nominal",      title: "Source" },
        { field: "region_season_init",type: "nominal",      title: "Region/Season/Init" },
        { field: "step",         type: "quantitative", title: "Lead time (h)" },
        { field: "value",             type: "quantitative", title: "Value", format: ".4f" },
      ],
    },
  };
}

// ---------------------------------------------------------------------------
// Legend — rendered as a zero-size chart above the table
// ---------------------------------------------------------------------------
let legendView = null;

async function renderLegend(filteredData) {
  const src = filteredData.length ? filteredData : DATA;
  const tinyMark = { type: "point", filled: true, opacity: 0, size: 0 };
  const spec = {
    config: { view: { stroke: null }, concat: { spacing: 32 } },
    hconcat: [
      {
        data: { values: src },
        mark: tinyMark,
        width: 1, height: 1,
        encoding: {
          shape: {
            field: "region_season_init",
            type: "nominal",
            legend: {
              orient: "bottom",
              direction: "horizontal",
              title: "Region / Season / Init / Group",
              labelLimit: 400,
              symbolType: "circle", symbolSize: 120,
            },
          },
        },
      },
      {
        data: { values: src },
        mark: tinyMark,
        width: 1, height: 1,
        encoding: {
          color: {
            field: "source",
            type: "nominal",
            scale: { domain: ALL_SOURCES },
            legend: {
              orient: "bottom",
              direction: "horizontal",
              title: "Source",
              symbolType: "circle", symbolSize: 120,
            },
          },
        },
      },
    ],
  };
  try {
    if (legendView) { try { legendView.finalize(); } catch (e) {} }
    const result = await vegaEmbed(
      document.getElementById("legend-chart"), spec, { actions: false }
    );
    legendView = result.view;
  } catch (e) { console.warn("legend render error", e); }
}

// ---------------------------------------------------------------------------
// Main update
// ---------------------------------------------------------------------------

// Debounce so rapid filter changes don't spawn N simultaneous re-renders
let _updateTimer = null;
function scheduleUpdate() {
  clearTimeout(_updateTimer);
  _updateTimer = setTimeout(updateChart, 250);
}

// Monotonic counter: each call to updateChart increments it.
// Async cell renders check this to abort if they've been superseded.
let _epoch = 0;

async function updateChart() {
  const epoch = ++_epoch;
  console.log("[dashboard] updateChart epoch=" + epoch);

  const selRegions = getSelected("region-select");
  const selSeasons = getSelected("season-select");
  const selInits   = getSelected("init-select");
  const selSources = getSelected("source-select");
  const selMetrics = getSelected("metric-select");
  const selParams  = getSelected("param-select");

  const selStationGroups = getSelected("station-group-select");

  // Filter data by region / season / init / source / station_group
  // (metric and param are handled per cell)
  let filtered = DATA;
  if (selRegions.length)       filtered = filtered.filter(d => selRegions.includes(d.region));
  if (selSeasons.length)       filtered = filtered.filter(d => selSeasons.includes(d.season));
  if (selInits.length)         filtered = filtered.filter(d => selInits.includes(d.init_hour));
  if (selSources.length)       filtered = filtered.filter(d => selSources.includes(d.source));
  if (selStationGroups.length) filtered = filtered.filter(d => selStationGroups.includes(d.station_group));

  // Show / hide table columns (params)
  document.querySelectorAll("#chart-table thead th[data-param]").forEach(th => {
    th.style.display =
      (!selParams.length || selParams.includes(th.dataset.param)) ? "" : "none";
  });
  document.querySelectorAll("#chart-table tbody td[data-param]").forEach(td => {
    td.style.display =
      (!selParams.length || selParams.includes(td.dataset.param)) ? "" : "none";
  });

  // Show / hide table rows (metrics)
  document.querySelectorAll("#chart-table tbody tr[data-metric]").forEach(tr => {
    tr.style.display =
      (!selMetrics.length || selMetrics.includes(tr.dataset.metric)) ? "" : "none";
  });

  // Update legend (non-blocking)
  renderLegend(filtered);

  // Render each visible cell
  const cells = document.querySelectorAll("#chart-table .chart-cell");
  for (const el of cells) {
    const { metric, param } = el.dataset;
    const visible =
      (!selMetrics.length || selMetrics.includes(metric)) &&
      (!selParams.length  || selParams.includes(param));

    const key = cellKey(metric, param);

    if (!visible) {
      disposeView(key);
      el.innerHTML = "";
      continue;
    }

    // Dispose previous view for this cell
    disposeView(key);

    const cellData = filtered.filter(d => d.metric === metric && d.param === param);
    const spec = makeCellSpec(cellData);

    // Capture epoch for staleness check after await
    const myEpoch = epoch;
    try {
      const result = await vegaEmbed(el, spec, { actions: false });
      // If a newer updateChart fired while we were awaiting, discard this view
      if (_epoch !== myEpoch) {
        try { result.view.finalize(); } catch (e) {}
      } else {
        vegaViews.set(key, result.view);
      }
    } catch (e) {
      console.warn("cell render error", metric, param, e);
      var eb = document.getElementById("js-error-box");
      if (eb) { eb.style.display=""; eb.innerHTML += "<p>cell error [" + metric + "/" + param + "]: " + e + "</p>"; }
    }
  }

  attachZoomSync();
}

// ---------------------------------------------------------------------------
// Zoom synchronization across all chart cells
// ---------------------------------------------------------------------------
let _zoomSyncing = false;

function attachZoomSync() {
  vegaViews.forEach((view, key) => {
    view.addSignalListener("xZoom_tuple", (_name, value) => {
      if (_zoomSyncing) return;
      _zoomSyncing = true;
      vegaViews.forEach((otherView, otherKey) => {
        if (otherKey !== key) {
          try { otherView.signal("xZoom_tuple", value).run(); } catch (e) {}
        }
      });
      _zoomSyncing = false;
    });
  });
}

// ---------------------------------------------------------------------------
// Collapsible filter panel
// ---------------------------------------------------------------------------
function resizeChartScroll() {
  const scroll = document.getElementById("chart-scroll");
  const top = scroll.getBoundingClientRect().top + window.scrollY;
  scroll.style.maxHeight = `calc(100vh - ${top + 16}px)`;
}

(function () {
  const toggle  = document.getElementById("controls-toggle");
  const panel   = document.querySelector(".controls");
  const summary = document.getElementById("controls-summary");

  function updateSummary() {
    const parts = [
      getSelected("region-select"),
      getSelected("season-select"),
      getSelected("init-select"),
      getSelected("source-select"),
      getSelected("metric-select"),
      getSelected("param-select"),
      getSelected("station-group-select"),
    ].flatMap(v => v);
    summary.textContent = parts.join(", ");
  }

  toggle.addEventListener("click", () => {
    const collapsed = panel.classList.toggle("collapsed");
    toggle.textContent    = collapsed ? "▼ Show filters" : "▲ Hide filters";
    summary.style.display = collapsed ? "inline" : "none";
    if (collapsed) updateSummary();
    // Let the DOM reflow before measuring
    requestAnimationFrame(resizeChartScroll);
  });

  // Keep summary current when selections change (guard: some selects may be absent)
  ["region-select", "season-select", "init-select",
   "source-select", "metric-select", "param-select", "station-group-select"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", () => {
      if (panel.classList.contains("collapsed")) updateSummary();
    });
  });

  window.addEventListener("resize", resizeChartScroll);
})();

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
updateChart();
resizeChartScroll();
