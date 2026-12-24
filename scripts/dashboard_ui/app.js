(() => {
  const RUN_COLORS = [
    "#83a598", "#fe8019", "#b8bb26", "#d3869b", "#fabd2f",
    "#8ec07c", "#fb4934", "#d65d0e", "#b16286", "#689d6a",
  ];
  const HUE_COLORS = [
    "#00bcd4", "#2196f3", "#3f51b5", "#7e57c2", "#ab47bc", "#ec407a",
    "#e53935", "#fb8c00", "#fdd835", "#9ccc65", "#43a047", "#26a69a",
  ];

  const FID_CHART = {
    id: "fid",
    title: "FID (fid50k_full)",
    kind: "metric",
    metric: "fid50k_full",
    subtitle: "lower is better",
    hero: true,
  };

  const DIAG_CHARTS = [
    {
      id: "aug",
      title: "Augment p",
      subtitle: "augmentation probability (0–0.85)",
      kind: "series",
      keys: [{ key: "Progress/augment", label: "p", dash: "solid" }],
    },
    {
      id: "scores",
      title: "D Scores",
      subtitle: "real (solid) · fake (dashed) — steady symmetry around 0 is healthy",
      kind: "series",
      zeroLine: true,
      keys: [
        { key: "Loss/scores/real", label: "real", dash: "solid" },
        { key: "Loss/scores/fake", label: "fake", dash: "dashed" },
      ],
    },
    {
      id: "signs",
      title: "D Signs",
      subtitle: "real (solid) · fake (dashed) — near ±1 means D separates easily; watch D-gap",
      kind: "series",
      refLines: [0.7, -0.7],
      keys: [
        { key: "Loss/signs/real", label: "real", dash: "solid" },
        { key: "Loss/signs/fake", label: "fake", dash: "dashed" },
      ],
    },
    {
      id: "losses",
      title: "Losses (D / G)",
      subtitle: "D (solid) · G (dashed) — steady bands beat drifting trends",
      kind: "series",
      keys: [
        { key: "Loss/D/loss", label: "D", dash: "solid" },
        { key: "Loss/G/loss", label: "G", dash: "dashed" },
      ],
    },
    {
      id: "reg",
      title: "R1 Penalty & D Reg",
      subtitle: "r1_penalty (solid) · D/reg (dashed) — gradient penalty keeping D smooth",
      kind: "series",
      keys: [
        { key: "Loss/r1_penalty", label: "r1", dash: "solid" },
        { key: "Loss/D/reg", label: "D/reg", dash: "dashed" },
      ],
    },
    {
      id: "pl",
      title: "Path Length Penalty",
      subtitle: "lower = smoother W space (brief spike on resume is normal)",
      kind: "series",
      keys: [{ key: "Loss/pl_penalty", label: "pl", dash: "solid" }],
    },
    {
      id: "speed",
      title: "Training Speed (sec / kimg)",
      subtitle: "lower is faster · spikes show throttling or eval overhead",
      kind: "series",
      keys: [{ key: "Timing/sec_per_kimg", label: "sec/kimg", dash: "solid" }],
    },
  ];

  const loadPref = (k, fallback) => {
    try {
      const v = localStorage.getItem(k);
      return v == null ? fallback : v;
    } catch (_) {
      return fallback;
    }
  };
  const savePref = (k, v) => {
    try {
      localStorage.setItem(k, String(v));
    } catch (_) {}
  };

  const state = {
    groups: [],
    group: null,
    runs: [],
    selected: new Set(),
    runFilter: "",
    activeTab: "scalars",
    smoothing: 0,
    xAxis: "kimg",
    clipOutliers: true,
    logScale: new Set(),
    customCharts: [],
    compareVisible: loadPref("sg_compare_visible", "1") !== "0",
    diagVisible: loadPref("sg_diag_visible", "1") !== "0",
    fidHeight: ["m", "l", "xl"].includes(loadPref("sg_fid_height", "l")) ? loadPref("sg_fid_height", "l") : "l",
    glanceRun: "", // "" = auto
    disk: null,
    trainAlive: null, // a train.py is writing to this group; null = unknown
    autoRefreshSec: 0,
    autoRefreshTimer: null,
    // D-gap
    dgapMode: "noaug",
    dgapRight: "gap",
    evalPolling: null,
    evalWasRunning: false,
    // Images
    imgRunA: null,
    imgSnapA: null,
    imgRunB: "",
    imgSnapB: "",
    imgViewMode: "grid",
    imgCols: 4,
    imgClass: "", // "" = all, else class index
    gridInfoA: null,
    gridInfoB: null,
    // Lightbox
    lbOpen: false,
    lbTileIdx: 0,
    lbMode: "single", // single | wipe | sync
    lbScale: 1,
    lbTx: 0,
    lbTy: 0,
    lbWipePct: 50,
    lbPixelated: false,
    lbPeekingB: false,
    lbNaturalSize: 1024,
    // Palette
    hueRun: null,
    hueData: null,
    hueSnap: null,
  };

  const charts = new Map(); // id -> echarts instance
  const chartOptionsCache = new Map(); // id -> last option for expand modal
  const chartZooms = new Map(); // id -> { x: [start, end], y: [start, end] }
  let modalChart = null;

  const $ = (id) => document.getElementById(id);

  function fmtAge(sec) {
    if (sec == null) return "—";
    if (sec < 90) return `${Math.round(sec)}s`;
    if (sec < 5400) return `${Math.round(sec / 60)}m`;
    if (sec < 172800) return `${(sec / 3600).toFixed(1)}h`;
    return `${(sec / 86400).toFixed(1)}d`;
  }

  function fmtNum(v, digits = 2) {
    if (v == null || Number.isNaN(v)) return "—";
    return Number(v).toFixed(digits);
  }

  function runColor(runName) {
    const idx = state.runs.findIndex((r) => r.name === runName);
    return RUN_COLORS[(idx >= 0 ? idx : 0) % RUN_COLORS.length];
  }

  function selectedRuns() {
    return state.runs.filter((r) => state.selected.has(r.name));
  }

  function emaSmooth(pairs, alpha) {
    if (alpha <= 0 || pairs.length < 2) return pairs;
    const out = [pairs[0]];
    let prev = pairs[0][1];
    for (let i = 1; i < pairs.length; i++) {
      prev = alpha * prev + (1 - alpha) * pairs[i][1];
      out.push([pairs[i][0], prev]);
    }
    return out;
  }

  function getRunX(run) {
    if (state.xAxis === "hours") return run.series["Timing/total_hours"] || [];
    if (state.xAxis === "tick") return run.series["Progress/tick"] || [];
    return run.series["Progress/kimg"] || [];
  }

  function getPairs(run, key) {
    const xs = getRunX(run);
    const ys = run.series[key] || [];
    const pairs = [];
    const n = Math.min(xs.length, ys.length);
    for (let i = 0; i < n; i++) {
      if (xs[i] != null && ys[i] != null) {
        if (state.clipOutliers && i === 0 && n > 2) {
          const v0 = Math.abs(ys[0]);
          const v1 = Math.abs(ys[1]);
          if (v1 > 0 && v0 > v1 * 3.5) continue;
        }
        pairs.push([xs[i], ys[i]]);
      }
    }
    return emaSmooth(pairs, state.smoothing);
  }

  // Legend sits above the plot so it never collides with the x-axis name.
  const LEGEND = {
    type: "scroll",
    top: 6,
    left: 12,
    right: 12,
    itemWidth: 14,
    itemHeight: 8,
    textStyle: { color: "#bdae93", fontSize: 11, fontFamily: "ui-monospace, monospace" },
    pageIconColor: "#83a598",
    pageIconInactiveColor: "#504945",
    pageTextStyle: { color: "#bdae93" },
  };

  const TIP_STYLE = {
    backgroundColor: "rgba(29, 32, 33, 0.96)",
    borderColor: "#504945",
    borderWidth: 1,
    extraCssText: "box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45); border-radius: 6px;",
    textStyle: { color: "#ebdbb2", fontSize: 11.5, fontFamily: "ui-monospace, monospace" },
  };

  const fmtTipValue = (v, digits = null) => {
    if (typeof v !== "number") return v;
    if (digits != null) return v.toFixed(digits);
    if (Math.abs(v) >= 100) return v.toFixed(1);
    if (Math.abs(v) >= 10) return v.toFixed(2);
    return v.toFixed(4);
  };

  function isChartZoomed(id) {
    const z = chartZooms.get(id);
    if (!z) return false;
    return z.x[0] > 0.2 || z.x[1] < 99.8 || z.y[0] > 0.2 || z.y[1] < 99.8;
  }

  function syncResetButton(id) {
    const btn = document.querySelector(`[data-reset-zoom="${id}"]`);
    if (btn) btn.disabled = !isChartZoomed(id);
  }

  function resetChartZoom(id) {
    chartZooms.delete(id);
    const inst = charts.get(id);
    if (inst) {
      inst.dispatchAction({ type: "dataZoom", dataZoomIndex: 0, start: 0, end: 100 });
      inst.dispatchAction({ type: "dataZoom", dataZoomIndex: 1, start: 0, end: 100 });
    }
    syncResetButton(id);
  }

  function sliderZoomOptions(id, { hero = false } = {}) {
    const z = chartZooms.get(id) || { x: [0, 100], y: [0, 100] };
    const common = {
      type: "slider",
      filterMode: "none",
      brushSelect: false,
      showDetail: false,
      borderColor: "#3c3836",
      backgroundColor: "rgba(29, 32, 33, 0.72)",
      fillerColor: "rgba(131, 165, 152, 0.20)",
      handleSize: "100%",
      handleStyle: { color: "#83a598", borderColor: "#1d2021", borderWidth: 1 },
      moveHandleSize: 4,
      moveHandleStyle: { color: "#665c54" },
      emphasis: {
        handleStyle: { color: "#ebdbb2", borderColor: "#83a598" },
        moveHandleStyle: { color: "#83a598" },
      },
    };
    return [
      {
        ...common,
        xAxisIndex: 0,
        bottom: 8,
        left: 56,
        right: 38,
        height: hero ? 18 : 14,
        start: z.x[0],
        end: z.x[1],
        showDataShadow: hero ? "auto" : false,
        dataBackground: {
          lineStyle: { color: "#665c54", width: 1 },
          areaStyle: { color: "rgba(131, 165, 152, 0.08)" },
        },
        selectedDataBackground: {
          lineStyle: { color: "#83a598", width: 1 },
          areaStyle: { color: "rgba(131, 165, 152, 0.16)" },
        },
      },
      {
        ...common,
        yAxisIndex: 0,
        right: 8,
        top: 38,
        bottom: hero ? 64 : 58,
        width: hero ? 16 : 14,
        start: z.y[0],
        end: z.y[1],
        showDataShadow: false,
      },
    ];
  }

  function baseChartOption({ id = null, xName, yLog = false, series = [], hero = false, yDigits = null, extra = {} }) {
    // Series of one run share a name (one legend entry per run); `tip` tells them apart in the tooltip.
    const tipFormatter = (params) => {
      const rawPs = Array.isArray(params) ? params : [params];
      const ps = rawPs.filter((p) => !(series[p.seriesIndex] && series[p.seriesIndex].raw));
      if (!ps.length) return "";
      const xv = ps[0].axisValue;
      const headX = typeof xv === "number" ? (xName === "kimg" || xName === "tick" ? Math.round(xv) : fmtTipValue(xv)) : xv;
      const head = `${xName ? `${xName} ` : ""}${headX}`;
      const rows = ps.map((p) => {
        const label = (series[p.seriesIndex] && series[p.seriesIndex].tip) || p.seriesName;
        const v = Array.isArray(p.value) ? p.value[1] : p.value;
        return `<div class="tip-row">${p.marker}<span>${label}</span><b>${fmtTipValue(v, yDigits)}</b></div>`;
      });
      return `<div class="tip-head">${head}</div>${rows.join("")}`;
    };
    return {
      animation: false,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        ...TIP_STYLE,
        axisPointer: {
          type: "cross",
          lineStyle: { color: "rgba(235, 219, 178, 0.28)", width: 1, type: "dashed" },
          crossStyle: { color: "rgba(235, 219, 178, 0.22)", width: 1 },
          label: { backgroundColor: "#3c3836", color: "#ebdbb2", fontFamily: "ui-monospace, monospace", fontSize: 10.5 },
        },
        formatter: tipFormatter,
      },
      legend: LEGEND,
      grid: { left: 56, right: 38, top: 38, bottom: hero ? 64 : 58 },
      xAxis: {
        type: "value",
        name: xName || "",
        nameLocation: "middle",
        nameGap: 20,
        nameTextStyle: { color: "#a89984", fontSize: 10.5 },
        scale: true,
        axisLine: { lineStyle: { color: "#504945" } },
        axisTick: { lineStyle: { color: "#504945" } },
        axisLabel: { color: "#a89984", fontSize: 10.5, fontFamily: "ui-monospace, monospace" },
        splitLine: { show: true, lineStyle: { color: "rgba(235, 219, 178, 0.05)", type: "dashed" } },
      },
      yAxis: {
        type: yLog ? "log" : "value",
        scale: true,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: "#a89984", fontSize: 10.5, fontFamily: "ui-monospace, monospace" },
        splitLine: { lineStyle: { color: "rgba(235, 219, 178, 0.07)", type: "dashed" } },
      },
      // Horizontal + vertical scale sliders only (no inside wheel zoom, so page scrolling never gets hijacked).
      dataZoom: sliderZoomOptions(id, { hero }),
      series,
      ...extra,
    };
  }

  function ensureChart(id, el, { trackZoom = false } = {}) {
    let inst = charts.get(id);
    if (inst && inst.getDom() !== el) {
      inst.dispose();
      inst = null;
    }
    if (!inst) {
      inst = echarts.init(el, null, { renderer: "canvas" });
      if (trackZoom) {
        inst.on("datazoom", () => {
          const opt = inst.getOption();
          const dz = opt && opt.dataZoom;
          if (dz && dz.length >= 2) {
            chartZooms.set(id, {
              x: [dz[0].start ?? 0, dz[0].end ?? 100],
              y: [dz[1].start ?? 0, dz[1].end ?? 100],
            });
            syncResetButton(id);
          }
        });
      }
      charts.set(id, inst);
    }
    return inst;
  }

  function resizeVisibleCharts() {
    for (const inst of charts.values()) {
      const dom = inst.getDom();
      if (dom && dom.offsetWidth > 0 && dom.offsetHeight > 0) {
        inst.resize();
      }
    }
    if (modalChart) modalChart.resize();
  }

  // --- Data fetching ---
  async function apiJson(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  }

  async function refreshGpu() {
    try {
      const data = await apiJson("/api/gpu");
      const strip = $("gpuStrip");
      if (data.error && !(data.gpus || []).length) {
        strip.innerHTML = `<div class="gpu-pill hot" title="${data.error.replace(/"/g, "&quot;")}"><span class="dot"></span><span>GPU stats n/a</span></div>`;
        return;
      }
      strip.innerHTML = (data.gpus || [])
        .map((g) => {
          const cls = g.util >= 80 ? "hot" : g.util >= 25 ? "busy" : "";
          const gbU = g.mem_used == null ? "?" : (g.mem_used / 1024).toFixed(1);
          const gbT = g.mem_total == null ? "?" : (g.mem_total / 1024).toFixed(0);
          return `<div class="gpu-pill ${cls}" title="GPU ${g.index}: ${g.name} (${g.temp ?? "?"}°C)">
            <span class="dot"></span>
            <span>GPU${g.index} ${g.util ?? "?"}% · ${gbU}/${gbT}G</span>
          </div>`;
        })
        .join("");
      for (const sel of [$("evalGpuSelect"), document.querySelector('[data-vform="walk"] [data-p="gpu"]')]) syncGpuSelect(sel, data.gpus || []);
    } catch (_) {}
  }

  // Lists every GPU with its free memory, starting on the emptiest.
  function syncGpuSelect(sel, gpus) {
    if (!sel || !gpus.length) return;
    const free = (g) => (g.mem_total ?? 0) - (g.mem_used ?? 0);
    const keep = sel.options.length ? sel.value : String(gpus.reduce((a, g) => (free(g) > free(a) ? g : a)).index);
    sel.innerHTML = gpus.map((g) => `<option value="${g.index}">GPU ${g.index} · ${(free(g) / 1024).toFixed(1)}G free</option>`).join("");
    if (gpus.some((g) => String(g.index) === keep)) sel.value = keep;
  }

  async function loadGroups() {
    const data = await apiJson("/api/groups");
    state.groups = data.groups || [];
    const sel = $("groupSelect");
    sel.innerHTML = state.groups
      .map((g) => `<option value="${g.name}">${g.name} (${g.count})</option>`)
      .join("");
    if (!state.group && state.groups.length) {
      state.group = state.groups.reduce((a, b) => (b.mtime > a.mtime ? b : a)).name; // most recently active
    }
    sel.value = state.group || "";
    if (state.group) await loadGroup(state.group, true);
  }

  async function loadGroup(group, resetSelection = false) {
    if (group !== state.group) {
      vid.snaps = null;
      vid.tlRuns = null;
      state.glanceRun = "";
      chartZooms.clear();
    }
    state.group = group;
    const data = await apiJson(`/api/group/${encodeURIComponent(group)}`);
    const prevNames = new Set(state.runs.map((r) => r.name));
    state.runs = data.runs || [];
    state.disk = data.disk || null;
    state.trainAlive = data.train_alive ?? null;

    if (resetSelection || state.selected.size === 0) {
      state.selected = new Set(state.runs.map((r) => r.name));
    } else {
      // Auto-select newly discovered runs; drop vanished runs
      const curNames = new Set(state.runs.map((r) => r.name));
      for (const n of [...state.selected]) {
        if (!curNames.has(n)) state.selected.delete(n);
      }
      for (const r of state.runs) {
        if (!prevNames.has(r.name)) state.selected.add(r.name);
      }
    }

    syncImageSelectors();
    syncHueSelectors();
    renderSidebar();
    renderAll();
  }

  // --- Sidebar ---
  function fmtLr(v) {
    if (v == null || !Number.isFinite(v)) return null;
    if (v >= 0.01) return String(v);
    return v.toExponential().replace(/\.?0+e/, "e").replace("e-0", "e-");
  }

  function fmtRunDur(sec) {
    if (sec == null || !Number.isFinite(sec)) return "—";
    if (sec < 60) return `${Math.round(sec)}s`;
    const m = Math.round(sec / 60);
    if (m < 60) return `${m}m`;
    const h = Math.floor(m / 60);
    if (h < 24) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
    return `${Math.floor(h / 24)}d ${h % 24}h`;
  }

  function runDurationSec(r) {
    const ts = finite(r.series["Timing/total_sec"]);
    if (!ts.length) return null;
    const live = !isStale(r) && (r === lastOf(state.runs) ? state.trainAlive !== false : false);
    return ts[ts.length - 1] + (live ? r.age_sec || 0 : 0);
  }

  function updateRunCountBadge() {
    const el = $("runCountBadge");
    if (el) el.textContent = `${state.selected.size}/${state.runs.length}`;
  }

  function renderSidebar() {
    updateRunCountBadge();
    const list = $("runList");
    const q = state.runFilter.trim().toLowerCase();
    const runsToShow = [...state.runs].reverse().filter((r) => {
      if (!q) return true;
      const o = r.opts;
      const hay = `${r.name} gamma${o.gamma} fz${o.freezed} ${o.aug_mode} ${o.subset}`.toLowerCase();
      return hay.includes(q);
    });

    // Identify the best FID across all runs in the group for a subtle badge accent.
    const groupBestFid = state.runs.reduce((best, r) => {
      for (const p of r.metrics.fid50k_full || []) if (p.value < best) best = p.value;
      return best;
    }, Infinity);

    list.innerHTML = runsToShow
      .map((r) => {
        const checked = state.selected.has(r.name);
        const col = runColor(r.name);
        const kimgs = finite(r.series["Progress/kimg"]);
        const lastK = kimgs.length ? Math.round(kimgs[kimgs.length - 1]) : 0;
        const startK = r.opts.resume_kimg || 0;
        const deltaK = kimgs.length && startK > 0 && lastK > startK ? lastK - startK : null;
        const fids = r.metrics.fid50k_full || [];
        const lastFid = fids.length ? fids[fids.length - 1].value : null;
        const bestFid = fids.length ? Math.min(...fids.map((x) => x.value)) : null;
        const hasBest = bestFid != null && Math.abs(bestFid - groupBestFid) < 1e-6;
        const isLive = !isStale(r) && (r === lastOf(state.runs) ? state.trainAlive !== false : false);
        const durSec = runDurationSec(r);
        const durTxt = fmtRunDur(durSec);
        const durTip = durSec != null
          ? `Run duration: ${fmtDur(durSec)}${r.age_sec != null ? ` · updated ${fmtAge(r.age_sec)} ago` : ""}`
          : (r.age_sec != null ? `Updated ${fmtAge(r.age_sec)} ago` : "No ticks logged");
        const o = r.opts;
        const augStr = o.aug_mode === "ada" ? `ada ${o.ada_target}` : o.aug_mode === "fixed" ? `p=${o.augment_p}` : "noaug";
        const pills = [
          o.gamma != null ? `γ${o.gamma}` : null,
          o.freezed ? `fz${o.freezed}` : null,
          augStr,
          o.glr ? fmtLr(o.glr) : null,
          o.gpus ? `${o.gpus}g` : null,
          o.subset && o.subset.includes("dedup") ? "dedup" : null,
        ].filter(Boolean);
        const fidStr = lastFid == null ? null : lastFid.toFixed(lastFid < 20 ? 2 : 1);

        return `<div class="run-item ${checked ? "" : "unchecked"}" data-run="${r.name}" style="--run-color:${col}">
          <div class="run-item-top">
            <input type="checkbox" ${checked ? "checked" : ""}>
            <span class="run-id">${r.short}</span>
            ${isLive ? `<span class="live-dot" title="Active (${fmtAge(r.age_sec)} ago)"></span>` : ""}
            <div class="run-metrics-mini">
              ${fidStr != null ? `<span class="fid-badge ${hasBest ? "best" : ""}" title="Latest FID ${lastFid.toFixed(2)} · best ${bestFid.toFixed(2)}">${fidStr}</span>` : ""}
            </div>
          </div>
          <div class="run-meta">
            <span class="run-meta-kimg" title="${deltaK != null ? `Resumed @ ${startK}k → ${lastK}k (+${deltaK}k trained)` : `${lastK} kimg`}">${lastK}k${deltaK != null ? `<span class="run-meta-delta">+${deltaK}k</span>` : ""}</span>
            <span class="run-meta-dur" title="${durTip}">${durTxt}</span>
          </div>
          <div class="run-pills">
            ${pills.map((p) => `<span class="pill">${p}</span>`).join("")}
          </div>
        </div>`;
      })
      .join("");

    list.querySelectorAll(".run-item").forEach((el) => {
      const name = el.dataset.run;
      el.addEventListener("click", (e) => {
        if (e.target.tagName !== "INPUT") {
          const cb = el.querySelector("input");
          cb.checked = !cb.checked;
        }
        const cb = el.querySelector("input");
        if (cb.checked) state.selected.add(name);
        else state.selected.delete(name);
        el.classList.toggle("unchecked", !cb.checked);
        updateRunCountBadge();
        renderAll();
      });
      el.addEventListener("mouseenter", () => highlightRun(name, true));
      el.addEventListener("mouseleave", () => highlightRun(name, false));
    });
  }

  function highlightRun(runName, on) {
    const run = state.runs.find((r) => r.name === runName);
    if (!run) return;
    for (const inst of charts.values()) {
      const opt = inst.getOption();
      if (!opt || !opt.series) continue;
      opt.series.forEach((s, idx) => {
        if (s.name === run.short) {
          inst.dispatchAction({ type: on ? "highlight" : "downplay", seriesIndex: idx });
        }
      });
    }
  }


  // --- At-a-glance tiles (current run) ---
  const HEALTH = {
    windowKimg: 600,
    recentKimg: 300,
    staleBestKimg: 240,
    hardStaleKimg: 360,
    minEvals: 4,
    improvePct: -0.35,
    acuteRatio: 1.15,
    twoEvalRatio: 1.10,
    medWindow: 3,
    medRegressRatio: 1.05,
    medRegressSlope: 0.2,
    gapWindowKimg: 400,
    gapRisePer100: 0.1,
  };
  // A resume that changes one of these restarts the FID trend window.
  const TREND_KEYS = ["gamma", "glr", "dlr", "aug_mode", "augment_p", "ada_target", "freezed", "subset"];
  const STATUS_ICON = { green: "✓", amber: "≈", red: "✕", grey: "■", neutral: "…" };

  const lastOf = (a) => (a && a.length ? a[a.length - 1] : null);
  const finite = (a) => (a || []).filter((v) => v != null && Number.isFinite(v));
  function median(a) {
    if (!a.length) return null;
    const v = [...a].sort((x, y) => x - y);
    const m = v.length >> 1;
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  }

  function fmtDur(sec) {
    if (sec == null || !Number.isFinite(sec)) return "—";
    const m = Math.round(sec / 60);
    if (m < 60) return `${m}m`;
    const h = Math.floor(m / 60);
    if (h < 48) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
    return `${Math.floor(h / 24)}d ${h % 24}h`;
  }

  const fmtGB = (b) => (b == null ? "—" : `${(b / 1e9).toFixed(b >= 1e10 ? 0 : 1)} GB`);

  const tickSec = (run) => median(finite((run.series["Timing/sec_per_tick"] || []).slice(-10)));
  // Ticks arrive every sec_per_tick plus snapshot/FID maintenance; allow for both.
  const isStale = (run) => run.age_sec == null || run.age_sec > 2.5 * (tickSec(run) ?? 600) + 600;

  function lineageSegments(run) {
    // The run plus the runs it resumed from, oldest first; each parent ends at its child's resume kimg.
    const segs = [];
    const seen = new Set();
    let hi = Infinity;
    for (let r = run; r && !seen.has(r.name); r = getRunByName(r.opts.resume_run)) {
      seen.add(r.name);
      segs.unshift({ run: r, hi });
      hi = r.opts.resume_kimg ?? 0;
    }
    return segs;
  }

  function lineagePoints(segs, pick) {
    // A child's point replaces its parent's at the same kimg.
    const byK = new Map();
    for (const { run, hi } of segs) {
      for (const p of pick(run)) if (p.kimg != null && p.kimg <= hi) byK.set(p.kimg, p);
    }
    return [...byK.values()].sort((a, b) => a.kimg - b.kimg);
  }

  function trendStart(segs) {
    for (let i = segs.length - 1; i > 0; i--) {
      const a = segs[i - 1].run.opts;
      const b = segs[i].run.opts;
      const keys = TREND_KEYS.filter((k) => String(a[k]) !== String(b[k]));
      if (keys.length) return { kimg: b.resume_kimg ?? 0, keys };
    }
    return null;
  }

  function theilSen(pts) {
    // Median pairwise slope: one noisy eval can't swing it.
    const slopes = [];
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const dx = pts[j].kimg - pts[i].kimg;
        if (dx > 0) slopes.push((pts[j].value - pts[i].value) / dx);
      }
    }
    return median(slopes);
  }

  function rollingBestMedian(fids, k) {
    let bestV = Infinity;
    let bestK = 0;
    let bestIdx = 0;
    for (let i = k - 1; i < fids.length; i++) {
      const m = median(fids.slice(i - k + 1, i + 1).map((p) => p.value));
      if (m < bestV) {
        bestV = m;
        bestK = fids[i].kimg;
        bestIdx = i;
      }
    }
    return { value: bestV, kimg: bestK, since: fids.length - 1 - bestIdx };
  }

  function fidTrend(fids, start) {
    if (!fids.length) return { level: "neutral", label: "Warming up", reason: "no FID evals yet" };
    const scopedAll = start ? fids.filter((p) => p.kimg >= start.kimg) : fids;
    const scoped = scopedAll.length ? scopedAll : fids;
    const latest = lastOf(scoped);
    const best = fids.reduce((a, b) => (b.value < a.value ? b : a));
    const sinceBest = fids.length - 1 - fids.indexOf(best);
    const bestTxt = `best ${best.value.toFixed(2)} @ ${best.kimg}`;

    let win = scoped.filter((p) => p.kimg >= latest.kimg - HEALTH.windowKimg);
    if (win.length < HEALTH.minEvals && scoped.length >= HEALTH.minEvals) win = scoped.slice(-HEALTH.minEvals);
    const medV = median(win.map((p) => p.value));
    const rate = win.length >= 2 && medV ? ((theilSen(win) * 100) / medV) * 100 : 0;

    // Acute blowup: single large jump (>= +15%) or 2 consecutive evals >= +10% above best.
    if (sinceBest >= 1 && latest.value >= best.value * HEALTH.acuteRatio) {
      const pct = ((latest.value / best.value - 1) * 100).toFixed(1);
      return { level: "red", label: "Regressing", reason: `FID ${latest.value.toFixed(2)}, +${pct}% vs ${bestTxt}` };
    }
    if (fids.length >= 3 && sinceBest >= 2 && fids.slice(-2).every((p) => p.value >= best.value * HEALTH.twoEvalRatio)) {
      const pct = ((latest.value / best.value - 1) * 100).toFixed(1);
      return { level: "red", label: "Regressing", reason: `FID ${latest.value.toFixed(2)}, +${pct}% for 2 evals vs ${bestTxt}` };
    }

    // Sustained regression: 3-eval median >= +5% above best 3-eval median for >= 3 evals while the window slope is rising.
    if (scoped.length >= HEALTH.medWindow + 2) {
      const bm = rollingBestMedian(scoped, HEALTH.medWindow);
      const recMed = median(scoped.slice(-HEALTH.medWindow).map((p) => p.value));
      if (bm.since >= HEALTH.medWindow && recMed >= bm.value * HEALTH.medRegressRatio && rate > HEALTH.medRegressSlope) {
        const pct = ((recMed / bm.value - 1) * 100).toFixed(1);
        return {
          level: "red",
          label: "Regressing",
          reason: `3-eval median ${recMed.toFixed(2)} (+${pct}% vs ${bm.value.toFixed(2)} @ ${bm.kimg}) · ${bestTxt}`,
        };
      }
    }

    if (win.length < HEALTH.minEvals) {
      const why = start && win.length < fids.length ? ` since ${start.keys.join(", ")} changed @ ${start.kimg}` : "";
      return { level: "neutral", label: "Warming up", reason: `${win.length}/${HEALTH.minEvals} FID evals${why} · ${bestTxt}` };
    }

    // Guard against an old drop masking a recent flatline.
    const recent = scoped.filter((p) => p.kimg >= latest.kimg - HEALTH.recentKimg);
    const recMedV = median(recent.map((p) => p.value));
    const recRate = recent.length >= HEALTH.minEvals && recMedV ? ((theilSen(recent) * 100) / recMedV) * 100 : rate;
    const sinceBestK = latest.kimg - best.kimg;
    const hardStale = sinceBestK >= HEALTH.hardStaleKimg;
    const flatRecent = sinceBestK >= HEALTH.staleBestKimg && recent.length >= HEALTH.minEvals && recRate > -0.2;
    const staleBest = hardStale || flatRecent;

    if (rate <= HEALTH.improvePct && !staleBest) {
      const reason = `FID ${rate > 0 ? "+" : "−"}${Math.abs(rate).toFixed(1)}% / 100 kimg over last ${latest.kimg - win[0].kimg} kimg · ${bestTxt}`;
      return { level: "green", label: "Improving", reason };
    }
    if (hardStale && rate <= HEALTH.improvePct) {
      return { level: "amber", label: "Plateau", reason: `no new best for ${sinceBestK} kimg · ${bestTxt}` };
    }
    const dispRate = flatRecent ? recRate : rate;
    const dispSpan = flatRecent ? latest.kimg - recent[0].kimg : latest.kimg - win[0].kimg;
    const reason = `FID ${dispRate > 0 ? "+" : "−"}${Math.abs(dispRate).toFixed(1)}% / 100 kimg over last ${dispSpan} kimg · ${bestTxt}`;
    return { level: "amber", label: "Plateau", reason };
  }

  function classifyHealth(run, trend, alive) {
    const o = run.opts;
    const kimg = lastOf(run.series["Progress/kimg"]);
    const was = { detail: `was ${trend.label.toLowerCase()}: ${trend.reason}` };
    if (run.nonfinite && run.nonfinite.length) {
      return { level: "red", label: "Diverged", reason: `non-finite ${run.nonfinite.join(", ")} @ ${Math.round(kimg)} kimg` };
    }
    if (kimg == null) {
      return alive ? { level: "neutral", label: "Starting", reason: "train.py running, no tick logged yet" }
        : { level: "grey", label: "Stopped", reason: "no ticks logged" };
    }
    if (o.total_kimg != null && kimg >= o.total_kimg) {
      return { level: "grey", label: "Finished", reason: `reached ${o.total_kimg} kimg`, ...was };
    }
    const stale = isStale(run);
    if (stale && alive) {
      return {
        level: "red",
        label: "Stalled",
        reason: `no tick for ${fmtDur(run.age_sec)} (normally every ~${fmtDur(tickSec(run))}) but train.py is still running`,
        ...was,
      };
    }
    if (stale || alive === false) return { level: "grey", label: "Stopped", reason: `last tick ${fmtAge(run.age_sec)} ago`, ...was };
    return trend;
  }

  function sparkOption(data, { name, fmt, markX = null }) {
    return {
      animation: false,
      grid: { left: 3, right: 5, top: 5, bottom: 3 },
      xAxis: { type: "value", show: false, min: "dataMin", max: "dataMax" },
      yAxis: { type: "value", show: false, scale: true },
      tooltip: { trigger: "axis", ...TIP_STYLE, axisPointer: { type: "line", lineStyle: { color: "#7c6f64" } }, formatter: (ps) => fmt(ps[0].value) },
      series: [
        {
          name,
          type: "line",
          data,
          showSymbol: false,
          lineStyle: { width: 1.5, color: "#a89984" },
          itemStyle: { color: "#a89984" },
          markLine: markX == null ? undefined : {
            silent: true, symbol: "none", label: { show: false },
            lineStyle: { color: "#7c6f64", type: "dashed" }, data: [{ xAxis: markX }],
          },
        },
        { name, type: "scatter", data: data.slice(-1), symbolSize: 8, itemStyle: { color: "#83a598" }, tooltip: { show: false } },
      ],
    };
  }

  function autoGlanceRun() {
    // The run train.py is writing to, else the most recently updated one.
    if (state.trainAlive && state.runs.length) return lastOf(state.runs);
    return state.runs.reduce((a, b) => (a && (a.last_ts ?? 0) >= (b.last_ts ?? 0) ? a : b), null);
  }

  function renderGlance() {
    const auto = autoGlanceRun();
    const run = getRunByName(state.glanceRun) || auto;
    const sel = $("glanceRunSelect");
    sel.innerHTML = `<option value="">auto${auto ? ` (${auto.short})` : ""}</option>` +
      [...state.runs].reverse().map((r) => `<option value="${esc(r.name)}">${esc(r.short)}</option>`).join("");
    sel.value = run && state.glanceRun ? state.glanceRun : "";

    const grid = $("glanceGrid");
    if (!run) {
      $("glanceRunInfo").innerHTML = "";
      grid.innerHTML = `<div class="empty-state">No runs in this group.</div>`;
      return;
    }

    const s = run.series;
    const o = run.opts;
    const segs = lineageSegments(run);
    const start = trendStart(segs);
    const fids = lineagePoints(segs, (r) => r.metrics.fid50k_full || []);
    // Only the group's newest run can belong to a live train.py; null = unknown.
    const alive = run === lastOf(state.runs) ? state.trainAlive : false;
    const live = !isStale(run) && alive !== false;
    const health = classifyHealth(run, fidTrend(fids, start), alive);
    const kimg = lastOf(s["Progress/kimg"]) ?? o.resume_kimg ?? 0;
    const spkRows = (s["Timing/sec_per_kimg"] || []).map((v, i) => [(s["Progress/kimg"] || [])[i], v]).slice(1)
      .filter(([k, v]) => k != null && v != null);
    const spkNow = median(spkRows.slice(-5).map((p) => p[1]));
    const spkRun = median(spkRows.map((p) => p[1]));
    const tick = lastOf(s["Progress/tick"]);

    $("glanceRunInfo").innerHTML = `<strong>${esc(run.short)}</strong>
      ${live ? `<span class="live-dot"></span><span>live</span>` : `<span>${esc(health.label.toLowerCase())}</span>`}
      ${tick != null ? `<span>· tick ${tick}</span>` : ""}
      <span>· updated ${fmtAge(run.age_sec)} ago</span>
      ${segs.length > 1 ? `<span>· resumed from ${segs.slice(0, -1).reverse().map((sg) => esc(sg.run.short)).join(" ← ")}</span>` : ""}`;

    // FID
    const latest = lastOf(fids);
    const prev = fids.length > 1 ? fids[fids.length - 2] : null;
    const bestF = fids.length ? fids.reduce((a, b) => (b.value < a.value ? b : a)) : null;
    const snapK = (o.snapshot_ticks || 0) * (o.kimg_per_tick || 0);
    const lastPklK = run.pkls.length ? parseInt(lastOf(run.pkls).match(/(\d+)\.pkl$/)[1], 10) : o.resume_kimg;
    let nextEval = "";
    if (live && snapK && lastPklK != null) {
      const nextK = lastPklK + snapK;
      nextEval = nextK <= kimg ? "evaluating now" : `next eval @ ${nextK} · ~${fmtDur((nextK - kimg) * spkNow)}`;
    }
    let fidDelta = "";
    if (latest && prev) {
      const d = latest.value - prev.value;
      fidDelta = `<span class="${d < 0 ? "delta-good" : d > 0 ? "delta-bad" : ""}">${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d).toFixed(2)}</span> vs prev eval`;
    }

    // Progress
    const total = o.total_kimg;
    const pct = total ? Math.min(100, (kimg / total) * 100) : null;
    const eta = live && total && spkNow ? ` · ETA ${fmtDur((total - kimg) * spkNow)}` : "";

    // Elapsed: total_sec resets per process, so sum each lineage segment's last tick at or before its end.
    const segSec = (r, hi) => {
      const ks = r.series["Progress/kimg"] || [];
      const ts = r.series["Timing/total_sec"] || [];
      for (let i = ks.length - 1; i >= 0; i--) if (ks[i] != null && ks[i] <= hi + 1 && ts[i] != null) return ts[i];
      return 0;
    };
    const extra = live ? run.age_sec || 0 : 0;
    const runSec = segSec(run, Infinity) + extra;
    const lineageSec = segs.reduce((acc, sg) => acc + segSec(sg.run, sg.hi), 0) + extra;
    const t0 = run.timestamps[0] != null && s["Timing/total_sec"]?.[0] != null ? (run.timestamps[0] - s["Timing/total_sec"][0]) * 1000 : null;
    const startedTxt = t0 ? new Date(t0).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" }) : "—";

    // Speed
    const slow = spkNow && spkRun && spkNow > spkRun * 1.2;

    // Discriminator
    const augP = lastOf(finite(s["Progress/augment"]));
    const augTag = o.aug_mode === "ada" ? `ADA → ${o.ada_target}` : o.aug_mode === "fixed" ? "fixed" : "off";
    const signR = lastOf(finite(s["Loss/signs/real"]));
    const signF = lastOf(finite(s["Loss/signs/fake"]));
    const gaps = lineagePoints(segs, (r) => r.dgap)
      .map((p) => ({ kimg: p.kimg, v: p.noaug?.gap_train_unseen }))
      .filter((p) => p.v != null);
    // Single evals are noisy (±0.3); judge the gap by its slope over a long window.
    const gapWin = gaps.filter((p) => p.kimg >= (lastOf(gaps)?.kimg ?? 0) - HEALTH.gapWindowKimg).map((p) => ({ kimg: p.kimg, value: p.v }));
    const gapRate = gapWin.length >= HEALTH.minEvals ? theilSen(gapWin) * 100 : null;
    const gapRising = gapRate != null && gapRate >= HEALTH.gapRisePer100;
    const gapTxt = gaps.length
      ? `mem gap ${lastOf(gaps).v.toFixed(2)}${gapRate != null ? ` · ${gapRate >= 0 ? "+" : "−"}${Math.abs(gapRate).toFixed(2)} / 100 kimg` : ` @ ${lastOf(gaps).kimg}`}`
      : `<span class="muted">mem gap not evaluated</span>`;

    // Snapshots & disk
    const sizeOf = (key) => [...segs].reverse().map((sg) => sg.run[key]).find((v) => v != null) ?? 0;
    const free = state.disk ? state.disk.free : null;
    const remaining = total ? Math.max(0, total - kimg) : 0;
    const imgK = (o.image_snapshot_ticks || 0) * (o.kimg_per_tick || 0);
    const need = remaining && snapK && imgK ? (remaining / snapK) * sizeOf("pkl_bytes") + (remaining / imgK) * sizeOf("fakes_bytes") : 0;
    const diskWarn = free != null && (need > free * 0.8 || free < 20e9);
    const diskBad = free != null && need > free;
    const fakes = run.images.filter((im) => im.kind === "fakes");
    const latestImg = lastOf(fakes);
    const nowSec = Date.now() / 1000;

    const flag = (lvl, text) => `<div class="kpi-flag lvl-${lvl}"><span class="status-icon">▲</span>${text}</div>`;

    grid.innerHTML = `
      <div class="kpi kpi-wide kpi-status lvl-${health.level}">
        <div class="kpi-label">Health</div>
        <div class="status-line"><span class="status-icon">${STATUS_ICON[health.level]}</span><span class="kpi-value">${health.label}</span></div>
        <div class="kpi-sub">${esc(health.reason)}</div>
        ${health.detail ? `<div class="kpi-sub muted">${esc(health.detail)}</div>` : ""}
        <div id="glance-spark-fid" class="kpi-spark tall"></div>
      </div>
      <div class="kpi">
        <div class="kpi-label">FID</div>
        <div class="kpi-value">${latest ? latest.value.toFixed(2) : "—"}${latest && latest === bestF ? `<span class="kpi-badge">best</span>` : ""}</div>
        <div class="kpi-sub">${fidDelta || (latest ? `@ ${latest.kimg} kimg` : "no evals yet")}</div>
        ${bestF && latest !== bestF ? `<div class="kpi-sub">best ${bestF.value.toFixed(2)} @ ${bestF.kimg}</div>` : ""}
        ${nextEval ? `<div class="kpi-sub">${nextEval}</div>` : ""}
      </div>
      <div class="kpi">
        <div class="kpi-label">Progress</div>
        <div class="kpi-value">${Math.round(kimg)}<span class="kpi-unit">${total ? `/ ${total} kimg` : "kimg"}</span></div>
        ${pct != null ? `<div class="meter"><span style="width:${pct.toFixed(1)}%"></span></div>` : ""}
        <div class="kpi-sub">${pct != null ? `${pct.toFixed(0)}%` : ""}${eta}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Elapsed</div>
        <div class="kpi-value">${fmtDur(runSec)}</div>
        <div class="kpi-sub">${segs.length > 1 ? `lineage ${fmtDur(lineageSec)} · ${segs.length} runs` : "this run only"}</div>
        <div class="kpi-sub">started ${startedTxt}</div>
      </div>
      <div class="kpi${slow ? " kpi-warn" : ""}">
        <div class="kpi-label">Speed</div>
        <div class="kpi-value">${spkNow != null ? spkNow.toFixed(0) : "—"}<span class="kpi-unit">s/kimg</span></div>
        <div class="kpi-sub">run median ${spkRun != null ? spkRun.toFixed(0) : "—"} · tick ~${fmtDur(tickSec(run))}</div>
        ${slow ? flag("amber", `${Math.round((spkNow / spkRun - 1) * 100)}% slower than run median`) : ""}
        <div id="glance-spark-speed" class="kpi-spark"></div>
      </div>
      <div class="kpi${gapRising ? " kpi-warn" : ""}">
        <div class="kpi-label">Discriminator</div>
        <div class="kpi-value">${augP != null ? `p ${augP.toFixed(3)}` : "—"}<span class="kpi-unit">${augTag}</span></div>
        <div class="kpi-sub">signs real ${fmtNum(signR)} · fake ${fmtNum(signF)}</div>
        <div class="kpi-sub">${gapTxt}</div>
        ${gapRising ? flag("amber", `memorization gap opening over last ${HEALTH.gapWindowKimg} kimg`) : ""}
      </div>
      <div class="kpi${diskWarn ? " kpi-warn" : ""}">
        <div class="kpi-label">Snapshots &amp; disk</div>
        <div class="kpi-value">${fmtGB(free)}<span class="kpi-unit">free</span></div>
        ${need ? `<div class="kpi-sub">finishing needs ~${fmtGB(need)}</div>` : ""}
        ${diskWarn ? flag(diskBad ? "red" : "amber", diskBad ? "not enough space to finish" : "disk getting tight") : ""}
        <div class="kpi-sub">${latestImg ? `samples @ ${latestImg.kimg} · ${fmtAge(nowSec - latestImg.mtime)} ago` : "no samples yet"}</div>
      </div>`;

    if (fids.length > 1) {
      ensureChart("glance-fid", $("glance-spark-fid")).setOption(
        sparkOption(fids.map((p) => [p.kimg, p.value]), {
          name: "FID",
          fmt: ([k, v]) => `${k} kimg · FID <b>${v.toFixed(2)}</b>`,
          markX: start ? start.kimg : null,
        }),
        true
      );
    }
    if (spkRows.length > 1) {
      ensureChart("glance-speed", $("glance-spark-speed")).setOption(
        sparkOption(spkRows, { name: "sec/kimg", fmt: ([k, v]) => `${Math.round(k)} kimg · <b>${v.toFixed(1)}</b> s/kimg` }),
        true
      );
    }
  }

  // --- Tab 1: Scalars ---
  function renderCompareTable() {
    const wrap = $("compareTableWrap");
    $("toggleCompareBtn").textContent = state.compareVisible ? "Hide" : "Show";
    wrap.style.display = state.compareVisible ? "block" : "none";
    const runs = selectedRuns();
    if (!runs.length) {
      wrap.innerHTML = `<div class="empty-state">Select one or more runs from the sidebar.</div>`;
      return;
    }

    const cols = [
      { key: "short", label: "Run" },
      { key: "kimg", label: "kimg", num: true },
      { key: "lastFid", label: "Last FID", num: true },
      { key: "bestFid", label: "Best FID", num: true },
      { key: "augCfg", label: "Aug", diffable: true },
      { key: "curP", label: "Cur p", num: true },
      { key: "gamma", label: "γ", diffable: true, num: true },
      { key: "freezed", label: "Freezed", diffable: true, num: true },
      { key: "glr", label: "G LR", diffable: true, num: true },
      { key: "dlr", label: "D LR", diffable: true, num: true },
      { key: "gpus", label: "GPUs", diffable: true, num: true },
      { key: "subset", label: "Subset", diffable: true },
      { key: "dEvals", label: "D-Eval", num: true },
      { key: "age", label: "Updated", num: true },
    ];

    const rows = runs.map((r) => {
      const kimgs = r.series["Progress/kimg"] || [];
      const curP = r.series["Progress/augment"] || [];
      const fids = (r.metrics.fid50k_full || []).map((x) => x.value);
      const o = r.opts;
      return {
        _name: r.name,
        short: r.short,
        kimg: kimgs.length ? Math.round(kimgs[kimgs.length - 1]) : 0,
        lastFid: fids.length ? fids[fids.length - 1].toFixed(2) : "—",
        bestFid: fids.length ? Math.min(...fids).toFixed(2) : "—",
        augCfg: o.aug_mode === "ada" ? `ada(${o.ada_target})` : o.aug_mode === "fixed" ? `fixed(${o.augment_p})` : "none",
        curP: curP.length && curP[curP.length - 1] != null ? curP[curP.length - 1].toFixed(3) : "—",
        gamma: o.gamma ?? "—",
        freezed: o.freezed ?? 0,
        glr: o.glr ?? "—",
        dlr: o.dlr ?? "—",
        gpus: o.gpus ?? "—",
        subset: (o.subset || "full").replace(/\.json$/, ""),
        dEvals: `${r.dgap.length}/${r.pkls.length}`,
        age: fmtAge(r.age_sec),
      };
    });

    const diffKeys = new Set();
    for (const c of cols) {
      if (!c.diffable || rows.length < 2) continue;
      const vals = new Set(rows.map((r) => String(r[c.key])));
      if (vals.size > 1) diffKeys.add(c.key);
    }

    const bestOverallFid = Math.min(
      ...rows.map((r) => parseFloat(r.bestFid)).filter((v) => !Number.isNaN(v))
    );

    wrap.innerHTML = `<table class="data-table">
      <thead><tr>${cols.map((c) => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows
          .map((row) => {
            const col = runColor(row._name);
            return `<tr data-run="${esc(row._name)}">${cols
              .map((c) => {
                if (c.key === "short") {
                  return `<td><span class="swatch" style="background:${col}"></span><strong>${row.short}</strong></td>`;
                }
                const cls = [];
                if (c.num) cls.push("num");
                if (diffKeys.has(c.key)) cls.push("diff");
                if (c.key === "bestFid" && parseFloat(row.bestFid) === bestOverallFid) cls.push("good");
                return `<td class="${cls.join(" ")}">${row[c.key]}</td>`;
              })
              .join("")}</tr>`;
          })
          .join("")}
      </tbody>
    </table>`;

    wrap.querySelectorAll("tbody tr[data-run]").forEach((tr) => {
      tr.addEventListener("mouseenter", () => highlightRun(tr.dataset.run, true));
      tr.addEventListener("mouseleave", () => highlightRun(tr.dataset.run, false));
    });
  }

  function populateCustomMetricSelect() {
    const keys = new Set();
    for (const r of state.runs) {
      for (const k of Object.keys(r.series)) keys.add(k);
    }
    const sel = $("customMetricSelect");
    const prev = sel.value;
    const sorted = [...keys].sort();
    sel.innerHTML = sorted.map((k) => `<option value="${k}">${k}</option>`).join("");
    if (prev && keys.has(prev)) sel.value = prev;
    else if (keys.has("Resources/peak_gpu_mem_gb")) sel.value = "Resources/peak_gpu_mem_gb";
  }

  function buildScalarOption(spec, runs) {
    const yLog = state.logScale.has(spec.id);
    const series = [];

    if (spec.kind === "metric") {
      let bestAll = null;
      for (const r of runs) {
        const raw = (r.metrics[spec.metric] || []).filter((p) => p.kimg != null).map((p) => [p.kimg, p.value]);
        if (!raw.length) continue;
        for (const [k, v] of raw) {
          if (!bestAll || v < bestAll.value) bestAll = { kimg: k, value: v, run: r.short };
        }
        const col = runColor(r.name);
        const pts = emaSmooth(raw, state.smoothing);
        if (state.smoothing > 0) {
          series.push({
            name: r.short,
            raw: true,
            type: "line",
            data: raw,
            silent: true,
            symbol: "circle",
            symbolSize: 4,
            lineStyle: { width: 1.1, color: col, opacity: 0.24 },
            itemStyle: { color: col, opacity: 0.28 },
            tooltip: { show: false },
          });
        }
        series.push({
          name: r.short,
          type: "line",
          data: pts,
          symbol: "circle",
          symbolSize: state.smoothing > 0 ? 5 : 7,
          lineStyle: { width: 2.6, color: col },
          itemStyle: { color: col, borderColor: "#282828", borderWidth: 1.5 },
          emphasis: { focus: "series", lineStyle: { width: 3.2 } },
        });
      }
      if (bestAll && series.length) {
        const firstMain = series.find((s) => !s.raw) || series[0];
        firstMain.markLine = {
          silent: true,
          symbol: "none",
          lineStyle: { color: "rgba(184, 187, 38, 0.45)", type: "dashed", width: 1 },
          label: {
            show: true,
            position: "insideEndTop",
            formatter: `best ${bestAll.value.toFixed(2)} (${bestAll.run})`,
            color: "#b8bb26",
            fontFamily: "ui-monospace, monospace",
            fontSize: 10.5,
            backgroundColor: "rgba(29, 32, 33, 0.78)",
            padding: [2, 5],
            borderRadius: 3,
          },
          data: [{ yAxis: bestAll.value }],
        };
      }
      return baseChartOption({ id: spec.id, xName: "kimg", yLog, series, hero: !!spec.hero, yDigits: 2 });
    }

    const markLines = [];
    if (spec.zeroLine) markLines.push({ yAxis: 0, lineStyle: { color: "#665c54", type: "dotted" } });
    if (spec.refLines) {
      for (const rv of spec.refLines) {
        markLines.push({ yAxis: rv, lineStyle: { color: "#665c54", type: "dashed" } });
      }
    }

    for (const r of runs) {
      const col = runColor(r.name);
      spec.keys.forEach((kd, idx) => {
        const pts = getPairs(r, kd.key);
        if (!pts.length) return;
        const s = {
          name: r.short,
          tip: spec.keys.length > 1 ? `${r.short} ${kd.label}` : r.short,
          type: "line",
          data: pts,
          showSymbol: false,
          lineStyle: { width: idx === 0 ? 2.1 : 1.6, type: kd.dash || "solid", color: col },
          itemStyle: { color: col },
          emphasis: { focus: "series" },
        };
        if (markLines.length && series.length === 0) {
          s.markLine = { silent: true, symbol: "none", label: { show: false }, data: markLines };
        }
        series.push(s);
      });
    }
    return baseChartOption({ id: spec.id, xName: state.xAxis, yLog, series });
  }

  function chartCardHtml(s) {
    const isLog = state.logScale.has(s.id);
    const zoomed = isChartZoomed(s.id);
    const sizeCtrl = s.hero
      ? `<div class="segmented segmented-sm" id="fidHeightGroup" title="FID chart height">
          <button data-fh="m" class="${state.fidHeight === "m" ? "active" : ""}">M</button>
          <button data-fh="l" class="${state.fidHeight === "l" ? "active" : ""}">L</button>
          <button data-fh="xl" class="${state.fidHeight === "xl" ? "active" : ""}">XL</button>
        </div>`
      : "";
    const boxCls = s.hero ? `chart-box hero-${state.fidHeight}` : "chart-box";
    return `<div class="card" data-cid="${s.id}">
      <div class="card-head">
        <div class="card-title">
          <span>${s.title}</span>
          ${s.subtitle ? `<span class="card-subtitle">${s.subtitle}</span>` : ""}
        </div>
        <div class="card-actions">
          ${sizeCtrl}
          <button class="btn btn-sm ${isLog ? "btn-active" : ""}" data-log="${s.id}" title="Toggle log Y axis">LOG</button>
          <button class="btn btn-sm btn-reset" data-reset-zoom="${s.id}" title="Reset X/Y zoom" ${zoomed ? "" : "disabled"}>↺</button>
          <button class="btn btn-sm" data-expand="${s.id}" title="Expand chart">⤢</button>
          ${s.custom ? `<button class="btn btn-sm" data-remove="${s.id}" title="Remove">✕</button>` : ""}
        </div>
      </div>
      <div id="chart-${s.id}" class="${boxCls}"></div>
    </div>`;
  }

  function bindChartCardActions(root) {
    root.querySelectorAll("[data-log]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.log;
        if (state.logScale.has(cid)) state.logScale.delete(cid);
        else state.logScale.add(cid);
        btn.classList.toggle("btn-active", state.logScale.has(cid));
        renderScalars();
      });
    });
    root.querySelectorAll("[data-reset-zoom]").forEach((btn) => {
      btn.addEventListener("click", () => resetChartZoom(btn.dataset.resetZoom));
    });
    root.querySelectorAll("[data-expand]").forEach((btn) => {
      btn.addEventListener("click", () => openChartModal(btn.dataset.expand));
    });
    root.querySelectorAll("[data-remove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.remove;
        state.customCharts = state.customCharts.filter((c) => c.id !== cid);
        chartZooms.delete(cid);
        if (charts.has(cid)) {
          charts.get(cid).dispose();
          charts.delete(cid);
        }
        renderScalars();
      });
    });
    const fhGroup = root.querySelector("#fidHeightGroup");
    if (fhGroup) {
      fhGroup.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.fidHeight = btn.dataset.fh;
          savePref("sg_fid_height", state.fidHeight);
          fhGroup.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
          const box = $("chart-fid");
          if (box) {
            box.className = `chart-box hero-${state.fidHeight}`;
            const inst = charts.get("fid");
            if (inst) inst.resize();
          }
        });
      });
    }
  }

  function renderScalars() {
    renderGlance();
    renderCompareTable();
    populateCustomMetricSelect();
    const runs = selectedRuns();

    // Hero FID card
    const heroWrap = $("fidHero");
    if (!heroWrap.querySelector('[data-cid="fid"]')) {
      heroWrap.innerHTML = chartCardHtml(FID_CHART);
      bindChartCardActions(heroWrap);
    }
    const fidEl = $("chart-fid");
    if (fidEl) {
      const opt = buildScalarOption(FID_CHART, runs);
      chartOptionsCache.set("fid", { title: FID_CHART.title, opt });
      ensureChart("fid", fidEl, { trackZoom: true }).setOption(opt, true);
      syncResetButton("fid");
    }

    // Diagnostics section
    const diagBody = $("diagBody");
    $("toggleDiagBtn").textContent = state.diagVisible ? "Hide" : `Show (${DIAG_CHARTS.length + state.customCharts.length})`;
    diagBody.style.display = state.diagVisible ? "block" : "none";
    if (!state.diagVisible) return;

    const grid = $("scalarGrid");
    const specs = [...DIAG_CHARTS, ...state.customCharts];
    const currentIds = [...grid.querySelectorAll(".card")].map((c) => c.dataset.cid).join(",");
    const nextIds = specs.map((s) => s.id).join(",");
    if (currentIds !== nextIds) {
      grid.innerHTML = specs.map(chartCardHtml).join("");
      bindChartCardActions(grid);
    }

    for (const spec of specs) {
      const el = $(`chart-${spec.id}`);
      if (!el) continue;
      const opt = buildScalarOption(spec, runs);
      chartOptionsCache.set(spec.id, { title: spec.title, opt });
      ensureChart(spec.id, el, { trackZoom: true }).setOption(opt, true);
      syncResetButton(spec.id);
    }
  }

  // --- Tab 2: D Generalization ---
  function renderDgap() {
    const runs = selectedRuns();

    // Update target dropdown
    const tsel = $("evalTargetSelect");
    const prevT = tsel.value;
    const totalPending = runs.reduce((acc, r) => acc + Math.max(0, r.pkls.length - r.dgap.length), 0);
    const opts = [
      `<option value="__ALL__">All selected (${totalPending} pending)</option>`,
      ...runs.map((r) => {
        const pend = Math.max(0, r.pkls.length - r.dgap.length);
        return `<option value="${r.name}">${r.short} (${r.dgap.length}/${r.pkls.length}, ${pend} pending)</option>`;
      }),
    ];
    tsel.innerHTML = opts.join("");
    if (prevT && [...tsel.options].some((o) => o.value === prevT)) tsel.value = prevT;

    const mode = state.dgapMode;
    const logitSeries = [];
    const rightSeries = [];
    const trows = [];

    for (const r of runs) {
      const col = runColor(r.name);
      const pts = r.dgap.filter((p) => p[mode]);
      if (!pts.length) continue;

      logitSeries.push({
        name: r.short,
        tip: `${r.short} train`,
        type: "line",
        data: pts.map((p) => [p.kimg, p[mode].train.mean]),
        symbol: "circle",
        symbolSize: 7,
        lineStyle: { width: 2.4, color: col },
        itemStyle: { color: col },
      });
      if (pts.some((p) => p[mode].near_unseen)) {
        logitSeries.push({
          name: r.short,
          tip: `${r.short} near_unseen`,
          type: "line",
          data: pts.filter((p) => p[mode].near_unseen).map((p) => [p.kimg, p[mode].near_unseen.mean]),
          symbol: "diamond",
          symbolSize: 7,
          lineStyle: { width: 2.0, type: "dotted", color: col },
          itemStyle: { color: col },
        });
      }
      logitSeries.push({
        name: r.short,
        tip: `${r.short} fake`,
        type: "line",
        data: pts.map((p) => [p.kimg, p[mode].fake.mean]),
        symbol: "triangle",
        symbolSize: 6,
        lineStyle: { width: 1.8, type: "dashed", color: col },
        itemStyle: { color: col },
      });

      if (state.dgapRight === "gap") {
        const gapPts = pts
          .filter((p) => p[mode].gap_train_unseen != null)
          .map((p) => [p.kimg, p[mode].gap_train_unseen]);
        if (gapPts.length) {
          const s = {
            name: r.short,
            tip: `${r.short} gap`,
            type: "line",
            data: gapPts,
            symbol: "circle",
            symbolSize: 7,
            lineStyle: { width: 2.5, color: col },
            itemStyle: { color: col },
          };
          if (rightSeries.length === 0) {
            s.markLine = {
              silent: true,
              symbol: "none",
              label: { show: false },
              data: [{ yAxis: 0, lineStyle: { color: "#7c6f64", type: "dashed" } }],
            };
          }
          rightSeries.push(s);
        }
      } else {
        rightSeries.push({
          name: r.short,
          tip: `${r.short} train sign`,
          type: "line",
          data: pts.map((p) => [p.kimg, p[mode].train.sign]),
          symbol: "circle",
          symbolSize: 6,
          lineStyle: { width: 2.3, color: col },
          itemStyle: { color: col },
        });
        if (pts.some((p) => p[mode].near_unseen)) {
          rightSeries.push({
            name: r.short,
            tip: `${r.short} near sign`,
            type: "line",
            data: pts.filter((p) => p[mode].near_unseen).map((p) => [p.kimg, p[mode].near_unseen.sign]),
            symbol: "diamond",
            symbolSize: 6,
            lineStyle: { width: 2.0, type: "dotted", color: col },
            itemStyle: { color: col },
          });
        }
      }

      for (const p of pts) {
        const m = p[mode];
        trows.push({
          runName: r.name,
          short: r.short,
          kimg: p.kimg,
          aug_p: p.augment_p,
          train: m.train.mean,
          train_s: m.train.sign,
          near: m.near_unseen ? m.near_unseen.mean : null,
          near_s: m.near_unseen ? m.near_unseen.sign : null,
          gap: m.gap_train_unseen ?? null,
          fake: m.fake.mean,
        });
      }
    }

    $("dgapRightTitle").textContent =
      state.dgapRight === "gap"
        ? `Memorization Gap: D(train) − D(near_unseen) [${mode}]`
        : `Real Signs: E[sign(D)] [${mode}]`;

    const optL = baseChartOption({ id: "dgap-logits", xName: "kimg", series: logitSeries });
    const optR = baseChartOption({ id: "dgap-gap", xName: "kimg", series: rightSeries });
    chartOptionsCache.set("dgap-logits", { title: `D Logits [${mode}]`, opt: optL });
    chartOptionsCache.set("dgap-gap", { title: $("dgapRightTitle").textContent, opt: optR });

    ensureChart("dgap-logits", $("chart-dgap-logits"), { trackZoom: true }).setOption(optL, true);
    ensureChart("dgap-gap", $("chart-dgap-gap"), { trackZoom: true }).setOption(optR, true);
    syncResetButton("dgap-logits");
    syncResetButton("dgap-gap");

    const twrap = $("dgapTableWrap");
    if (!trows.length) {
      twrap.innerHTML = `<div class="empty-state">No <code>eval-d-gap.jsonl</code> records yet for selected runs. Click <strong>Evaluate Missing Snapshots</strong> above.</div>`;
      return;
    }

    trows.sort((a, b) => a.short.localeCompare(b.short) || a.kimg - b.kimg);
    twrap.innerHTML = `<table class="data-table">
      <thead><tr>
        <th>Run</th><th>kimg</th><th>aug p</th>
        <th>D(train)</th><th>sign(tr)</th>
        <th>D(near)</th><th>sign(near)</th>
        <th>Gap (tr−near)</th><th>D(fake)</th>
      </tr></thead>
      <tbody>
        ${trows
          .map((row) => {
            const gapCls = row.gap == null ? "" : row.gap > 0.8 ? "bad" : row.gap > 0.35 ? "warn" : "good";
            return `<tr>
              <td><span class="swatch" style="background:${runColor(row.runName)}"></span><strong>${row.short}</strong></td>
              <td>${row.kimg}</td>
              <td>${fmtNum(row.aug_p, 3)}</td>
              <td>${fmtNum(row.train, 3)}</td>
              <td>${fmtNum(row.train_s, 3)}</td>
              <td>${fmtNum(row.near, 3)}</td>
              <td>${fmtNum(row.near_s, 3)}</td>
              <td class="${gapCls}">${row.gap != null ? (row.gap >= 0 ? "+" : "") + row.gap.toFixed(3) : "—"}</td>
              <td>${fmtNum(row.fake, 3)}</td>
            </tr>`;
          })
          .join("")}
      </tbody>
    </table>`;
  }

  async function pollEvalStatus() {
    try {
      const st = await apiJson("/api/eval/status");
      const box = $("evalLogBox");
      const btn = $("runEvalBtn");
      if (st.lines && st.lines.length) {
        box.style.display = "block";
        box.textContent = st.lines.join("\n");
        box.scrollTop = box.scrollHeight;
      }
      btn.disabled = !!st.running;
      btn.textContent = st.running ? "⏳ Evaluating..." : "▶ Evaluate Missing Snapshots";

      if (state.evalWasRunning && !st.running) {
        state.evalWasRunning = false;
        await loadGroup(state.group, false);
      }
      if (st.running) {
        state.evalWasRunning = true;
        if (!state.evalPolling) {
          state.evalPolling = setInterval(pollEvalStatus, 1200);
        }
      } else if (state.evalPolling) {
        clearInterval(state.evalPolling);
        state.evalPolling = null;
      }
    } catch (_) {}
  }

  async function triggerEval() {
    const target = $("evalTargetSelect").value;
    const gpu = $("evalGpuSelect").value;
    const runs = target === "__ALL__" ? selectedRuns().map((r) => r.name) : [target];
    if (!runs.length) return;
    try {
      await apiJson("/api/eval/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ group: state.group, runs, gpu }),
      });
      state.evalWasRunning = true;
      await pollEvalStatus();
    } catch (e) {
      const box = $("evalLogBox");
      box.style.display = "block";
      box.textContent = `Failed to start eval: ${e.message}`;
    }
  }

  // --- Tab 3: Images & Full-Res Zoom Lightbox ---
  function getRunByName(name) {
    return state.runs.find((r) => r.name === name) || null;
  }

  function syncImageSelectors() {
    const runsWithImgs = state.runs.filter((r) => r.images && r.images.length);
    const selA = $("imgRunASelect");
    const selB = $("imgRunBSelect");

    selA.innerHTML = runsWithImgs
      .map((r) => `<option value="${r.name}">${r.short} (${r.images.length})</option>`)
      .join("");
    selB.innerHTML =
      `<option value="">Off</option>` +
      runsWithImgs.map((r) => `<option value="${r.name}">${r.short} (${r.images.length})</option>`).join("");

    if (!state.imgRunA || !runsWithImgs.some((r) => r.name === state.imgRunA)) {
      state.imgRunA = runsWithImgs.length ? runsWithImgs[runsWithImgs.length - 1].name : null;
    }
    selA.value = state.imgRunA || "";

    if (state.imgRunB && !runsWithImgs.some((r) => r.name === state.imgRunB)) {
      state.imgRunB = "";
    }
    selB.value = state.imgRunB || "";

    syncSnapDropdown("A");
    syncSnapDropdown("B");
    syncImageClass();
  }

  function syncImageClass() {
    const classes = runClasses(state.imgRunA);
    $("imgClassField").style.display = classes ? "" : "none";
    if (!classes || +state.imgClass >= classes.length) state.imgClass = "";
    const sel = $("imgClassSelect");
    sel.innerHTML = `<option value="">All</option>` + (classes || []).map((c, i) => `<option value="${i}">${esc(c)}</option>`).join("");
    sel.value = state.imgClass;
  }

  // Conditional runs' snapshot grids give each row one class, cycling through the classes (setup_snapshot_image_grid).
  const tileClass = (i, cols, n) => Math.floor(i / cols) % n;
  const runClasses = (name) => (getRunByName(name) || {}).opts?.classes || null;
  const esc = (v) => String(v).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);

  function tileClassName(i) {
    const classes = runClasses(state.imgRunA);
    return classes && state.gridInfoA ? classes[tileClass(i, state.gridInfoA.cols, classes.length)] : null;
  }

  function visibleTiles(count) {
    const all = Array.from({ length: count }, (_, i) => i);
    const classes = runClasses(state.imgRunA);
    if (!classes || state.imgClass === "") return all;
    return all.filter((i) => tileClass(i, state.gridInfoA.cols, classes.length) === +state.imgClass);
  }

  function syncSnapDropdown(which) {
    const runName = which === "A" ? state.imgRunA : state.imgRunB;
    const sel = $(which === "A" ? "imgSnapASelect" : "imgSnapBSelect");
    const run = getRunByName(runName);
    if (!run || !run.images.length) {
      sel.innerHTML = `<option value="">—</option>`;
      sel.disabled = true;
      if (which === "A") state.imgSnapA = null;
      else state.imgSnapB = "";
      return;
    }
    sel.disabled = false;
    sel.innerHTML = run.images.map((im) => `<option value="${im.name}">${im.name}</option>`).join("");
    const cur = which === "A" ? state.imgSnapA : state.imgSnapB;
    if (cur && run.images.some((im) => im.name === cur)) {
      sel.value = cur;
    } else {
      const def =
        which === "A"
          ? run.images[run.images.length - 1].name
          : run.images[Math.max(0, run.images.length - 2)].name;
      sel.value = def;
      if (which === "A") state.imgSnapA = def;
      else state.imgSnapB = def;
    }
  }

  function stepSnap(which, delta) {
    const runName = which === "A" ? state.imgRunA : state.imgRunB;
    const snap = which === "A" ? state.imgSnapA : state.imgSnapB;
    const run = getRunByName(runName);
    if (!run || !run.images.length) return;
    const idx = run.images.findIndex((im) => im.name === snap);
    const next = Math.max(0, Math.min(run.images.length - 1, idx + delta));
    const name = run.images[next].name;
    if (which === "A") {
      state.imgSnapA = name;
      $("imgSnapASelect").value = name;
    } else {
      state.imgSnapB = name;
      $("imgSnapBSelect").value = name;
    }
    renderImages();
    if (state.lbOpen) renderLightboxContent();
  }

  function tileUrl(runName, snapName, idx, size = 384) {
    const run = getRunByName(runName);
    const im = run && run.images.find((x) => x.name === snapName);
    const v = im ? Math.floor(im.mtime) : 0;
    return `/api/tile/${encodeURIComponent(state.group)}/${encodeURIComponent(runName)}/${encodeURIComponent(snapName)}?idx=${idx}&size=${size}&v=${v}`;
  }

  async function renderImages() {
    const grid = $("imgGrid");
    const infoEl = $("imgGridInfo");
    if (!state.imgRunA || !state.imgSnapA) {
      grid.innerHTML = `<div class="empty-state">No snapshot images in this run group.</div>`;
      infoEl.textContent = "";
      state.imgRenderSig = null;
      return;
    }

    try {
      state.gridInfoA = await apiJson(
        `/api/grid_info/${encodeURIComponent(state.group)}/${encodeURIComponent(state.imgRunA)}/${encodeURIComponent(state.imgSnapA)}`
      );
    } catch (e) {
      grid.innerHTML = `<div class="empty-state">Error reading grid: ${e.message}</div>`;
      return;
    }

    const hasB = !!(state.imgRunB && state.imgSnapB);
    if (hasB) {
      try {
        state.gridInfoB = await apiJson(
          `/api/grid_info/${encodeURIComponent(state.group)}/${encodeURIComponent(state.imgRunB)}/${encodeURIComponent(state.imgSnapB)}`
        );
      } catch (_) {
        state.gridInfoB = null;
      }
    } else {
      state.gridInfoB = null;
    }

    // Skip DOM rebuild when nothing changed (avoids flicker on auto-refresh)
    const sig = [
      state.group, state.imgRunA, state.imgSnapA, state.gridInfoA.mtime,
      state.imgRunB, state.imgSnapB, state.gridInfoB ? state.gridInfoB.mtime : "",
      state.imgViewMode, state.imgCols, state.imgClass,
    ].join("|");
    if (sig === state.imgRenderSig && grid.children.length) return;
    state.imgRenderSig = sig;

    const count = hasB && state.gridInfoB ? Math.min(state.gridInfoA.count, state.gridInfoB.count) : state.gridInfoA.count;
    const tiles = visibleTiles(count);
    const shown = tiles.length === count ? count : `${tiles.length} of ${count}`;
    infoEl.textContent = `${shown} tiles · ${state.gridInfoA.tile_size}×${state.gridInfoA.tile_size} (${state.gridInfoA.cols}×${state.gridInfoA.rows})`;

    const effectiveView = hasB ? state.imgViewMode : "grid";
    const cols = effectiveView === "pair" ? Math.max(1, Math.floor(state.imgCols / 2)) : state.imgCols;
    grid.style.setProperty("--img-cols", String(cols));

    const runA = getRunByName(state.imgRunA);
    const runB = hasB ? getRunByName(state.imgRunB) : null;
    const labelA = `${runA ? runA.short : ""} ${state.imgSnapA.replace(".png", "")}`;
    const labelB = hasB ? `${runB ? runB.short : ""} ${state.imgSnapB.replace(".png", "")}` : "";
    const thumbSize = cols <= 3 ? 512 : 384;

    const cards = [];
    for (const i of tiles) {
      const urlA = tileUrl(state.imgRunA, state.imgSnapA, i, thumbSize);
      const urlB = hasB ? tileUrl(state.imgRunB, state.imgSnapB, i, thumbSize) : "";
      const cname = tileClassName(i);
      const tag = `#${String(i).padStart(2, "0")}${cname ? ` · ${esc(cname)}` : ""}`;

      if (effectiveView === "pair") {
        cards.push(`<div class="tile-card" data-tile="${i}">
          <div class="tile-pair">
            <div class="pair-cell">
              <img src="${urlA}" loading="lazy" alt="${tag} A">
              <span class="tile-badge">${tag} A</span>
            </div>
            <div class="pair-cell">
              <img src="${urlB}" loading="lazy" alt="${tag} B">
              <span class="tile-badge">B</span>
            </div>
          </div>
        </div>`);
      } else if (effectiveView === "wipe") {
        cards.push(`<div class="tile-card" data-tile="${i}">
          <div class="tile-media">
            <div class="wipe-wrap" data-card-wipe style="--wipe:50%">
              <img src="${urlB}" loading="lazy" alt="${tag} B">
              <div class="wipe-top"><img src="${urlA}" loading="lazy" alt="${tag} A"></div>
              <div class="wipe-line"><div class="wipe-handle">⇄</div></div>
              <span class="tile-badge">${tag} A</span>
              <span class="tile-badge right">B</span>
            </div>
          </div>
        </div>`);
      } else {
        cards.push(`<div class="tile-card" data-tile="${i}" title="Click to zoom ${labelA} ${tag}">
          <div class="tile-media">
            <img src="${urlA}" loading="lazy" alt="${tag}">
            <span class="tile-badge">${tag}</span>
          </div>
        </div>`);
      }
    }
    grid.innerHTML = cards.join("");

    // Bind wipe drag on wipe cards
    grid.querySelectorAll("[data-card-wipe]").forEach((wrap) => {
      const line = wrap.querySelector(".wipe-line");
      let dragging = false;
      const update = (clientX) => {
        const rect = wrap.getBoundingClientRect();
        const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
        wrap.style.setProperty("--wipe", `${pct}%`);
      };
      line.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        dragging = true;
        line.setPointerCapture(e.pointerId);
        update(e.clientX);
      });
      line.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        e.stopPropagation();
        update(e.clientX);
      });
      line.addEventListener("pointerup", (e) => {
        if (!dragging) return;
        e.stopPropagation();
        dragging = false;
      });
      line.addEventListener("click", (e) => e.stopPropagation());
    });

    grid.querySelectorAll(".tile-card").forEach((card) => {
      card.addEventListener("click", () => openLightbox(parseInt(card.dataset.tile, 10)));
    });
  }

  // --- Full-Resolution Pan/Zoom Lightbox ---
  function openLightbox(tileIdx) {
    if (!state.gridInfoA) return;
    state.lbOpen = true;
    state.lbTileIdx = tileIdx;
    state.lbNaturalSize = state.gridInfoA.tile_size || 1024;
    state.lbPeekingB = false;

    const hasB = !!(state.imgRunB && state.imgSnapB);
    $("lbCompareMode").style.display = hasB ? "inline-flex" : "none";
    if (!hasB) state.lbMode = "single";
    else if (state.imgViewMode === "wipe") state.lbMode = "wipe";
    else if (state.imgViewMode === "pair") state.lbMode = "sync";
    syncLbModeButtons();

    $("lightbox").classList.add("open");
    renderLightboxContent(true);
  }

  function closeLightbox() {
    state.lbOpen = false;
    state.lbPeekingB = false;
    $("lightbox").classList.remove("open");
    $("lbStage").innerHTML = "";
  }

  function syncLbModeButtons() {
    $("lbCompareMode").querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.dataset.lbmode === state.lbMode);
    });
  }

  function fitLightbox() {
    const stage = $("lbStage");
    const nat = state.lbNaturalSize;
    const isSync = state.lbMode === "sync" && state.imgRunB && state.imgSnapB;
    const availW = (isSync ? stage.clientWidth / 2 - 16 : stage.clientWidth) - 24;
    const availH = stage.clientHeight - 24;
    const scale = Math.max(0.2, Math.min(availW / nat, availH / nat));
    state.lbScale = scale;
    const paneW = isSync ? stage.clientWidth / 2 - 12 : stage.clientWidth;
    const paneH = stage.clientHeight - (isSync ? 16 : 0);
    state.lbTx = (paneW - nat * scale) / 2;
    state.lbTy = (paneH - nat * scale) / 2;
    applyLightboxTransform();
  }

  function setLightboxZoom(targetScale) {
    const stage = $("lbStage");
    const isSync = state.lbMode === "sync" && state.imgRunB && state.imgSnapB;
    const paneW = isSync ? stage.clientWidth / 2 - 12 : stage.clientWidth;
    const paneH = stage.clientHeight - (isSync ? 16 : 0);
    const cx = paneW / 2;
    const cy = paneH / 2;
    zoomAtPoint(targetScale, cx, cy);
  }

  function zoomAtPoint(newScale, cx, cy) {
    const clamped = Math.max(0.2, Math.min(12, newScale));
    const ratio = clamped / state.lbScale;
    state.lbTx = cx - (cx - state.lbTx) * ratio;
    state.lbTy = cy - (cy - state.lbTy) * ratio;
    state.lbScale = clamped;
    applyLightboxTransform();
  }

  function applyLightboxTransform() {
    const t = `translate(${state.lbTx}px, ${state.lbTy}px) scale(${state.lbScale})`;
    $("lbStage").querySelectorAll(".lb-single-layer").forEach((layer) => {
      layer.style.transform = t;
    });
    $("lbZoomReadout").textContent = `${Math.round(state.lbScale * 100)}%`;
  }

  function renderLightboxContent(resetFit = false) {
    if (!state.lbOpen || !state.gridInfoA) return;
    const stage = $("lbStage");
    const nat = state.lbNaturalSize;
    const hasB = !!(state.imgRunB && state.imgSnapB);
    const runA = getRunByName(state.imgRunA);
    const runB = hasB ? getRunByName(state.imgRunB) : null;
    const labelA = `${runA ? runA.short : ""} / ${state.imgSnapA}`;
    const labelB = hasB ? `${runB ? runB.short : ""} / ${state.imgSnapB}` : "";

    const total = hasB && state.gridInfoB ? Math.min(state.gridInfoA.count, state.gridInfoB.count) : state.gridInfoA.count;
    const cname = tileClassName(state.lbTileIdx);
    $("lbTitle").textContent = `Tile #${String(state.lbTileIdx).padStart(2, "0")} / ${total}${cname ? ` · ${cname}` : ""}`;
    $("lbSnapBadge").textContent = hasB ? `A: ${labelA}   vs   B: ${labelB}` : labelA;

    // Native size serves the cached lossless tile
    const urlA = tileUrl(state.imgRunA, state.imgSnapA, state.lbTileIdx, nat);
    const urlB = hasB ? tileUrl(state.imgRunB, state.imgSnapB, state.lbTileIdx, nat) : "";

    stage.classList.toggle("lb-pixelated", state.lbPixelated);

    if (hasB && state.lbMode === "sync") {
      stage.innerHTML = `<div class="lb-split">
        <div class="lb-pane" data-pan-surface>
          <div class="lb-pane-label">A: ${labelA}</div>
          <div class="lb-single-layer" style="width:${nat}px;height:${nat}px;">
            <img src="${urlA}" width="${nat}" height="${nat}" alt="A">
          </div>
        </div>
        <div class="lb-pane" data-pan-surface>
          <div class="lb-pane-label">B: ${labelB}</div>
          <div class="lb-single-layer" style="width:${nat}px;height:${nat}px;">
            <img src="${urlB}" width="${nat}" height="${nat}" alt="B">
          </div>
        </div>
      </div>`;
    } else if (hasB && state.lbMode === "wipe") {
      stage.innerHTML = `<div class="lb-pane" data-pan-surface style="width:100%;height:100%;border:none;border-radius:0;">
        <div class="lb-pane-label">A (left): ${labelA}</div>
        <div class="lb-pane-label" style="left:auto;right:10px;">B (right): ${labelB}</div>
        <div class="lb-single-layer" style="width:${nat}px;height:${nat}px;">
          <img src="${urlB}" width="${nat}" height="${nat}" style="position:absolute;inset:0;" alt="B">
          <img id="lbWipeImgA" src="${urlA}" width="${nat}" height="${nat}" style="position:absolute;inset:0;clip-path:inset(0 ${100 - state.lbWipePct}% 0 0);" alt="A">
        </div>
        <div id="lbWipeBar" class="wipe-line" style="left:${state.lbWipePct}%;"><div class="wipe-handle">⇄</div></div>
      </div>`;

      const bar = $("lbWipeBar");
      let draggingWipe = false;
      const moveWipe = (clientX) => {
        const rect = stage.getBoundingClientRect();
        const screenX = clientX - rect.left;
        const barPct = Math.max(0, Math.min(100, (screenX / rect.width) * 100));
        bar.style.left = `${barPct}%`;
        // Convert screen X to image-local clip percentage so wipe matches cursor even when zoomed/panned!
        const imgX = (screenX - state.lbTx) / state.lbScale;
        const imgPct = Math.max(0, Math.min(100, (imgX / nat) * 100));
        state.lbWipePct = barPct;
        const imgA = $("lbWipeImgA");
        if (imgA) imgA.style.clipPath = `inset(0 ${100 - imgPct}% 0 0)`;
      };
      bar.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        draggingWipe = true;
        bar.setPointerCapture(e.pointerId);
        moveWipe(e.clientX);
      });
      bar.addEventListener("pointermove", (e) => {
        if (!draggingWipe) return;
        e.stopPropagation();
        moveWipe(e.clientX);
      });
      bar.addEventListener("pointerup", () => { draggingWipe = false; });
    } else {
      stage.innerHTML = `<div class="lb-pane" data-pan-surface style="width:100%;height:100%;border:none;border-radius:0;">
        <div id="lbSingleTag" class="lb-pane-label">${state.lbPeekingB && hasB ? `B: ${labelB}` : `A: ${labelA}`}</div>
        <div class="lb-single-layer" style="width:${nat}px;height:${nat}px;">
          <img id="lbImgA" src="${urlA}" width="${nat}" height="${nat}" style="position:absolute;inset:0;display:${state.lbPeekingB && hasB ? "none" : "block"};" alt="A">
          ${hasB ? `<img id="lbImgB" src="${urlB}" width="${nat}" height="${nat}" style="position:absolute;inset:0;display:${state.lbPeekingB ? "block" : "none"};" alt="B">` : ""}
        </div>
      </div>`;
    }

    bindLightboxPanZoom();
    if (resetFit) fitLightbox();
    else applyLightboxTransform();
    syncWipeClipToTransform();
  }

  function syncWipeClipToTransform() {
    if (state.lbMode !== "wipe") return;
    const stage = $("lbStage");
    const imgA = $("lbWipeImgA");
    if (!imgA || !stage) return;
    const screenX = (state.lbWipePct / 100) * stage.clientWidth;
    const imgX = (screenX - state.lbTx) / state.lbScale;
    const imgPct = Math.max(0, Math.min(100, (imgX / state.lbNaturalSize) * 100));
    imgA.style.clipPath = `inset(0 ${100 - imgPct}% 0 0)`;
  }

  function bindLightboxPanZoom() {
    const surfaces = $("lbStage").querySelectorAll("[data-pan-surface]");
    surfaces.forEach((surface) => {
      let panning = false;
      let lastX = 0;
      let lastY = 0;

      surface.addEventListener("wheel", (e) => {
        e.preventDefault();
        const rect = surface.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        zoomAtPoint(state.lbScale * factor, cx, cy);
        syncWipeClipToTransform();
      }, { passive: false });

      // Pan only once the held pointer moves past a small threshold; a plain click never grabs.
      let pressed = false;
      let downX = 0;
      let downY = 0;
      const endPan = () => {
        pressed = false;
        panning = false;
        $("lbStage").classList.remove("grabbing");
      };

      surface.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault(); // stop native <img> drag, which would cancel the pointer stream
        pressed = true;
        downX = lastX = e.clientX;
        downY = lastY = e.clientY;
      });

      surface.addEventListener("pointermove", (e) => {
        if (!pressed) return;
        if (!(e.buttons & 1)) return endPan();
        if (!panning) {
          if (Math.hypot(e.clientX - downX, e.clientY - downY) < 4) return;
          panning = true;
          $("lbStage").classList.add("grabbing");
          surface.setPointerCapture(e.pointerId);
        }
        state.lbTx += e.clientX - lastX;
        state.lbTy += e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        applyLightboxTransform();
        syncWipeClipToTransform();
      });

      surface.addEventListener("pointerup", endPan);
      surface.addEventListener("pointercancel", endPan);
      surface.addEventListener("lostpointercapture", endPan);

      surface.addEventListener("dblclick", (e) => {
        const rect = surface.getBoundingClientRect();
        if (Math.abs(state.lbScale - 2) < 0.25) fitLightbox();
        else zoomAtPoint(2, e.clientX - rect.left, e.clientY - rect.top);
        syncWipeClipToTransform();
      });
    });
  }

  function stepTile(delta) {
    if (!state.gridInfoA) return;
    const total =
      state.imgRunB && state.gridInfoB
        ? Math.min(state.gridInfoA.count, state.gridInfoB.count)
        : state.gridInfoA.count;
    const tiles = visibleTiles(total);
    const pos = tiles.indexOf(state.lbTileIdx);
    state.lbTileIdx = tiles[(pos + delta + tiles.length) % tiles.length];
    renderLightboxContent(false);
  }

  // --- Tab 4: Palette (Huegrid) ---
  function syncHueSelectors() {
    const sel = $("hueRunSelect");
    sel.innerHTML = state.runs
      .map((r) => `<option value="${r.name}">${r.short} — ${r.name}</option>`)
      .join("");
    if (!state.hueRun || !state.runs.some((r) => r.name === state.hueRun)) {
      state.hueRun = state.runs.length ? state.runs[state.runs.length - 1].name : null;
    }
    sel.value = state.hueRun || "";
  }

  async function loadAndRenderHue() {
    if (!state.hueRun) return;
    $("hueStatus").textContent = "Computing hue histograms...";
    try {
      state.hueData = await apiJson(`/api/hue/${encodeURIComponent(state.group)}/${encodeURIComponent(state.hueRun)}`);
      $("hueStatus").textContent = `${state.hueData.rows.length} entries cached`;
      renderHueCharts();
    } catch (e) {
      $("hueStatus").textContent = `Error: ${e.message}`;
    }
  }

  function renderHueCharts() {
    const data = state.hueData;
    if (!data || !data.rows || !data.rows.length) return;
    const names = data.names;
    const rows = data.rows;

    const snapSel = $("hueSnapSelect");
    const snaps = rows.filter((r) => r.label !== "reals");
    snapSel.innerHTML = snaps.map((r) => `<option value="${r.label}">${r.label}</option>`).join("");
    if (!state.hueSnap || !snaps.some((r) => r.label === state.hueSnap)) {
      state.hueSnap = snaps.length ? snaps[snaps.length - 1].label : null;
    }
    snapSel.value = state.hueSnap || "";

    // Stacked bar
    const stackOpt = {
      animation: false,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "rgba(40, 40, 40, 0.96)",
        borderColor: "#665c54",
        textStyle: { color: "#ebdbb2", fontSize: 11.5, fontFamily: "ui-monospace, monospace" },
      },
      // Vertical, top-to-bottom in the same order as the stacked segments.
      legend: {
        ...LEGEND,
        type: "plain",
        orient: "vertical",
        top: "middle",
        left: "auto",
        right: 8,
        itemGap: 6,
        data: [...names].reverse(),
      },
      grid: { left: 46, right: 104, top: 18, bottom: 28 },
      xAxis: {
        type: "category",
        data: rows.map((r) => r.label),
        axisLine: { lineStyle: { color: "#504945" } },
        axisLabel: { color: "#bdae93", fontFamily: "ui-monospace, monospace", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#a89984", fontFamily: "ui-monospace, monospace", fontSize: 10.5 },
        splitLine: { lineStyle: { color: "#3c3836" } },
      },
      series: names.map((hn, bi) => ({
        name: hn,
        type: "bar",
        stack: "hue",
        emphasis: { focus: "series" },
        itemStyle: { color: HUE_COLORS[bi] },
        data: rows.map((r) => Number(r.bins[bi].toFixed(2))),
      })),
    };

    const stackChart = ensureChart("hue-stack", $("chart-hue-stack"));
    stackChart.setOption(stackOpt, true);
    stackChart.off("click");
    stackChart.on("click", (params) => {
      if (params.name && params.name !== "reals") {
        state.hueSnap = params.name;
        snapSel.value = params.name;
        renderHueDrift();
      }
    });
    chartOptionsCache.set("hue-stack", { title: "Hue Mix (% of page area)", opt: stackOpt });

    renderHueDrift();

    // Table
    $("hueTableWrap").innerHTML = `<table class="data-table">
      <thead><tr>
        <th>Snapshot</th>
        ${names.map((n, i) => `<th><span class="swatch" style="background:${HUE_COLORS[i]}"></span>${n}</th>`).join("")}
        <th>Total %</th>
      </tr></thead>
      <tbody>
        ${rows
          .map(
            (r) => `<tr>
              <td><strong>${r.label}</strong></td>
              ${r.bins.map((v) => `<td>${v.toFixed(2)}</td>`).join("")}
              <td><strong>${r.total.toFixed(1)}</strong></td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`;
  }

  function renderHueDrift() {
    const data = state.hueData;
    if (!data || !data.rows) return;
    const baseRow = data.rows.find((r) => r.label === "reals");
    const targetRow = data.rows.find((r) => r.label === state.hueSnap);
    if (!baseRow || !targetRow) return;

    const deltas = data.names.map((_, i) => Number((targetRow.bins[i] - baseRow.bins[i]).toFixed(2)));
    $("hueDriftTitle").textContent = `Hue Drift: ${targetRow.label} − ${baseRow.label} (Δ % pts)`;

    const driftOpt = {
      animation: false,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "rgba(40, 40, 40, 0.96)",
        borderColor: "#665c54",
        textStyle: { color: "#ebdbb2", fontSize: 11.5, fontFamily: "ui-monospace, monospace" },
        valueFormatter: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} pp`,
      },
      grid: { left: 48, right: 16, top: 18, bottom: 38 },
      xAxis: {
        type: "category",
        data: data.names,
        axisLine: { lineStyle: { color: "#504945" } },
        axisLabel: { color: "#bdae93", fontFamily: "ui-monospace, monospace", fontSize: 10.5, rotate: 25 },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#a89984", fontFamily: "ui-monospace, monospace", fontSize: 10.5 },
        splitLine: { lineStyle: { color: "#3c3836" } },
      },
      series: [
        {
          type: "bar",
          data: deltas.map((d, i) => ({
            value: d,
            itemStyle: { color: HUE_COLORS[i], opacity: 0.9 },
          })),
          markLine: {
            silent: true,
            symbol: "none",
            label: { show: false },
            data: [{ yAxis: 0, lineStyle: { color: "#7c6f64" } }],
          },
        },
      ],
    };

    ensureChart("hue-drift", $("chart-hue-drift")).setOption(driftOpt, true);
    chartOptionsCache.set("hue-drift", { title: $("hueDriftTitle").textContent, opt: driftOpt });
  }

  // --- Tab 5: Video ---
  const vid = {
    mode: "walk",
    walkRun: null,
    snaps: null, // ["run/pkl"]; null = default to the newest snapshot
    cls: "", // walk class; "" = tiles cycle through the classes
    tlRuns: null, // Set of run names; null = default to the newest run
    tiles: new Set([0]),
    tilesAllPending: false,
    tileSrc: null, // { key, run, snap, info }
    boxes: new Map(), // "group|run" -> [x0, y0, x1, y1, ref] from reals.png, or null
    boxLoading: new Set(),
    running: false,
    wasRunning: false,
    polling: null,
    videos: [],
    galleryGroup: null,
    gallerySig: null,
  };

  const pklKimg = (pkl) => {
    const m = pkl.match(/(\d+)\.pkl$/);
    return m ? parseInt(m[1], 10) : null;
  };
  const splitSnap = (key) => {
    const i = key.indexOf("/");
    return [key.slice(0, i), key.slice(i + 1)];
  };
  const snapLabel = (key) => {
    const [run, pkl] = splitSnap(key);
    const r = getRunByName(run);
    return `${r ? r.short : run}@${pklKimg(pkl)}k`;
  };
  const hasFakes = (r) => r.images.some((im) => im.kind === "fakes");
  const fmtBytes = (n) => (n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);

  function parseSeedCount(s) {
    let n = 0;
    for (const part of String(s).split(",")) {
      const p = part.trim();
      if (!p) continue;
      const m = p.match(/^(\d+)-(\d+)$/);
      if (m) {
        if (+m[2] < +m[1]) return null;
        n += +m[2] - +m[1] + 1;
      } else if (/^\d+$/.test(p)) n += 1;
      else return null;
    }
    return n || null;
  }

  function parseGrid(s) {
    const m = String(s).trim().match(/^(\d+)x(\d+)$/);
    return m && +m[1] > 0 && +m[2] > 0 ? [+m[1], +m[2]] : null;
  }

  const vidForm = (mode = vid.mode) => document.querySelector(`[data-vform="${mode}"]`);

  function readParams(form) {
    const out = {};
    form.querySelectorAll("[data-p]").forEach((el) => {
      if (el.type === "checkbox") out[el.dataset.p] = el.checked;
      else if (el.type === "number") out[el.dataset.p] = el.value === "" ? null : Number(el.value);
      else out[el.dataset.p] = el.value;
    });
    return out;
  }

  function writeParams(form, params) {
    form.querySelectorAll("[data-p]").forEach((el) => {
      const v = params[el.dataset.p];
      if (v === undefined) return;
      if (el.type === "checkbox") el.checked = !!v;
      else el.value = v == null ? "" : String(v);
    });
  }

  function nativeRes(runName) {
    const r = getRunByName(runName);
    return (r && r.opts.resolution) || 1024;
  }

  async function fetchBox(key, runName) {
    if (vid.boxLoading.has(key)) return;
    vid.boxLoading.add(key);
    let box = null;
    const r = getRunByName(runName);
    if (r && r.images.some((im) => im.kind === "reals")) {
      try {
        const info = await apiJson(`/api/grid_info/${encodeURIComponent(state.group)}/${encodeURIComponent(runName)}/reals.png?box=1`);
        box = [...info.content_box, info.tile_size];
      } catch (_) {}
    }
    vid.boxes.set(key, box);
    vid.boxLoading.delete(key);
    renderVidEstimate();
  }

  function barsBox(runNames) {
    // Mirrors make_video.bars_box; undefined while a run's box is still loading.
    const boxes = [];
    let pending = false;
    for (const name of new Set(runNames)) {
      const key = `${state.group}|${name}`;
      if (!vid.boxes.has(key)) {
        fetchBox(key, name);
        pending = true;
      } else if (vid.boxes.get(key)) boxes.push(vid.boxes.get(key));
    }
    if (pending) return undefined;
    if (!boxes.length) return null;
    const pick = (i, f) => f(...boxes.map((b) => b[i]));
    return [pick(0, Math.min), pick(1, Math.min), pick(2, Math.max), pick(3, Math.max), boxes[0][4]];
  }

  function tileDims(ts, box) {
    // [h, w] per tile, as make_video.tile_dims.
    return box ? [Math.floor((ts * (box[3] - box[1])) / box[4]), Math.floor((ts * (box[2] - box[0])) / box[4])] : [ts, ts];
  }

  function tlSnapshots() {
    // Mirrors make_video.timelapse_snapshots: a run resumed from the previous selected run
    // continues from its resume kimg, and the parent stops there.
    const runs = state.runs.filter((r) => vid.tlRuns && vid.tlRuns.has(r.name)).sort((a, b) => (a.name < b.name ? -1 : 1));
    const out = [];
    runs.forEach((r, i) => {
      const prev = runs[i - 1];
      const next = runs[i + 1];
      const lo = prev && r.opts.resume_run === prev.name ? r.opts.resume_kimg || 0 : -1;
      const hi = next && next.opts.resume_run === r.name ? next.opts.resume_kimg || 0 : Infinity;
      for (const im of r.images) {
        if (im.kind === "fakes" && im.kimg > lo && im.kimg <= hi) out.push({ run: r, im });
      }
    });
    return out;
  }

  function resumeLineage(run) {
    return lineageSegments(run).map((sg) => sg.run).filter(hasFakes).map((r) => r.name);
  }

  function videoPlan() {
    const p = readParams(vidForm());
    const fps = p.fps || 30;
    if (vid.mode === "walk") {
      if (!vid.snaps || !vid.snaps.length) return { error: "Pick at least one snapshot." };
      p.cls = walkClasses() ? vid.cls : "";
      const nSeeds = parseSeedCount(p.seeds);
      if (!nSeeds) return { error: "Seeds: use a list like 0-15,42." };
      const grid = parseGrid(p.grid);
      if (!grid) return { error: "Grid: use W×H like 2x2." };
      let frames;
      let note;
      if (p.path === "circle") {
        frames = Math.max(1, Math.round((p.loop_sec || 8) * fps));
        note = "loop";
      } else {
        const keys = Math.max(2, Math.floor(nSeeds / (grid[0] * grid[1])));
        frames = keys * Math.max(1, Math.round((p.sec_per_key || 2) * fps));
        note = `${keys} keyframes per tile`;
      }
      const ts = Number(p.tile_size) || nativeRes(splitSnap(vid.snaps[0])[0]);
      const box = p.crop_bars ? barsBox(vid.snaps.map((k) => splitSnap(k)[0])) : null;
      if (box === undefined) return { params: p, frames, fps, note: "measuring bars…" };
      const [th, tw] = tileDims(ts, box);
      const n = vid.snaps.length;
      const lh = p.label ? Math.max(20, Math.floor(ts / 16)) : 0;
      return { params: p, frames, fps, note, width: n * grid[0] * tw + 8 * (n - 1), height: grid[1] * th + lh };
    }

    if (!vid.tlRuns || !vid.tlRuns.size) return { error: "Pick at least one run." };
    if (!vid.tiles.size) return { error: "Pick at least one latent." };
    const snaps = tlSnapshots();
    if (!snaps.length) return { error: "No fakes snapshots in the selected runs." };
    const hold = Math.max(1, p.hold || 1);
    const xfade = Math.max(0, p.xfade || 0);
    const frames = snaps.length * hold + (snaps.length - 1) * xfade + Math.round((p.end_hold ?? 2) * fps);
    const info = vid.tileSrc ? vid.tileSrc.info : null;
    const all = !!info && vid.tiles.size === info.count;
    const nt = vid.tiles.size;
    const cols = Math.min(nt, p.cols || (all ? info.cols : Math.ceil(Math.sqrt(nt))));
    const ts = Number(p.tile_size) || nativeRes(snaps[0].run.name);
    const tiles = all ? "all" : [...vid.tiles].sort((a, b) => a - b).join(",");
    const box = p.crop_bars ? barsBox(snaps.map((s) => s.run.name)) : null;
    if (box === undefined) return { params: { ...p, tiles }, frames, fps, note: "measuring bars…" };
    const [th, tw] = tileDims(ts, box);
    const lh = p.label ? Math.max(20, Math.floor(ts / 16)) : 0;
    return {
      params: { ...p, tiles }, frames, fps, note: `${snaps.length} snapshot${snaps.length === 1 ? "" : "s"}`,
      width: cols * tw, height: Math.ceil(nt / cols) * th + lh,
    };
  }

  function renderVidEstimate() {
    const plan = videoPlan();
    $("vidFormError").textContent = plan.error || "";
    $("vidRenderBtn").disabled = !!plan.error || vid.running;
    $("vidRenderBtn").textContent = vid.running ? "Rendering…" : "Render";
    if (plan.error) {
      $("vidEstimate").textContent = "";
      return;
    }
    const secs = `${plan.frames} frames · ${(plan.frames / plan.fps).toFixed(1)} s`;
    if (plan.width == null) {
      $("vidEstimate").textContent = `${secs} · ${plan.note}`;
      return;
    }
    const w = plan.width + (plan.width % 2);
    const h = plan.height + (plan.height % 2);
    $("vidEstimate").textContent = `${secs} · ${w}×${h} · ${plan.note}`;
  }

  function setVidMode(mode) {
    vid.mode = mode;
    $("vidModeGroup").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.vmode === mode));
    document.querySelectorAll("[data-vform]").forEach((f) => { f.hidden = f.dataset.vform !== mode; });
    renderVideoTab();
  }

  function syncVidWalk() {
    const runs = state.runs.filter((r) => r.pkls.length);
    if (!vid.walkRun || !runs.some((r) => r.name === vid.walkRun)) {
      vid.walkRun = runs.length ? runs[runs.length - 1].name : null;
    }
    const sel = $("vidWalkRun");
    sel.innerHTML = runs.map((r) => `<option value="${r.name}">${r.short} (${r.pkls.length} snapshots)</option>`).join("");
    sel.value = vid.walkRun || "";

    if (vid.snaps === null) {
      const r = getRunByName(vid.walkRun);
      vid.snaps = r ? [`${r.name}/${r.pkls[r.pkls.length - 1]}`] : [];
    }
    vid.snaps = vid.snaps
      .filter((k) => {
        const [run, pkl] = splitSnap(k);
        const r = getRunByName(run);
        return r && r.pkls.includes(pkl);
      })
      .sort();

    const run = getRunByName(vid.walkRun);
    $("vidPklChips").innerHTML = run
      ? run.pkls
          .map((pkl) => {
            const key = `${run.name}/${pkl}`;
            return `<button class="chip ${vid.snaps.includes(key) ? "active" : ""}" data-snap="${key}">${pklKimg(pkl)}k</button>`;
          })
          .join("")
      : `<span class="vid-hint">No network snapshots in this group.</span>`;

    $("vidSnapSelected").innerHTML = vid.snaps.length
      ? `<span class="vid-hint">Selected:</span>` +
        vid.snaps
          .map((k) => {
            const col = runColor(splitSnap(k)[0]);
            return `<span class="chip chip-tag"><span class="swatch" style="background:${col}"></span>${snapLabel(k)}<button data-unsnap="${k}" title="Remove" aria-label="Remove ${snapLabel(k)}">×</button></span>`;
          })
          .join("")
      : "";

    const classes = walkClasses();
    $("vidClassField").style.display = classes ? "" : "none";
    if (!classes || +vid.cls >= classes.length) vid.cls = "";
    $("vidClass").innerHTML =
      `<option value="">cycle per tile</option>` + (classes || []).map((c, i) => `<option value="${i}">${esc(c)}</option>`).join("");
    $("vidClass").value = vid.cls;
  }

  const walkClasses = () => (vid.snaps || []).map((k) => runClasses(splitSnap(k)[0])).find(Boolean) || runClasses(vid.walkRun);

  function syncVidTimelapse() {
    const runs = state.runs.filter(hasFakes);
    if (vid.tlRuns === null) vid.tlRuns = new Set(runs.length ? resumeLineage(runs[runs.length - 1]) : []);
    for (const n of [...vid.tlRuns]) if (!runs.some((r) => r.name === n)) vid.tlRuns.delete(n);

    $("vidTlRuns").innerHTML = runs.length
      ? runs
          .map((r) => {
            const n = r.images.filter((im) => im.kind === "fakes").length;
            return `<button class="chip ${vid.tlRuns.has(r.name) ? "active" : ""}" data-tlrun="${r.name}">
              <span class="swatch" style="background:${runColor(r.name)}"></span>${r.short}<span class="chip-dim">${n}</span>
            </button>`;
          })
          .join("")
      : `<span class="vid-hint">No fakes snapshots in this group.</span>`;
    syncTilePicker();
  }

  async function syncTilePicker() {
    const picker = $("vidTilePicker");
    const names = [...vid.tlRuns].sort();
    const run = getRunByName(names[names.length - 1]) || state.runs.filter(hasFakes).slice(-1)[0];
    if (!run) {
      picker.innerHTML = "";
      $("vidTileClasses").innerHTML = "";
      vid.tileSrc = null;
      $("vidTileInfo").textContent = "";
      return;
    }
    const fakes = run.images.filter((im) => im.kind === "fakes");
    const im = fakes[fakes.length - 1];
    const key = `${state.group}|${run.name}|${im.name}`;
    if (!vid.tileSrc || vid.tileSrc.key !== key) {
      let info;
      try {
        info = await apiJson(
          `/api/grid_info/${encodeURIComponent(state.group)}/${encodeURIComponent(run.name)}/${encodeURIComponent(im.name)}`
        );
      } catch (e) {
        picker.innerHTML = `<div class="empty-state">Error reading grid: ${e.message}</div>`;
        return;
      }
      vid.tileSrc = { key, run: run.name, snap: im.name, kimg: im.kimg, short: run.short, info };
      picker.style.setProperty("--picker-cols", String(info.cols));
      picker.innerHTML = Array.from({ length: info.count }, (_, i) => `
        <button class="tile-pick" data-tile="${i}" title="Latent #${i}">
          <img src="${tileUrl(run.name, im.name, i, 160)}" loading="lazy" alt="Latent ${i}">
          <span class="tile-badge">#${String(i).padStart(2, "0")}</span>
        </button>`).join("");
      $("vidTileClasses").innerHTML = (runClasses(run.name) || [])
        .map((c, i) => `<button class="btn btn-sm" data-tclass="${i}" title="Latents in the ${esc(c)} rows">${esc(c)}</button>`)
        .join("");
    }
    const { info } = vid.tileSrc;
    if (vid.tilesAllPending) {
      vid.tiles = new Set(Array.from({ length: info.count }, (_, i) => i));
      vid.tilesAllPending = false;
    }
    for (const t of [...vid.tiles]) if (t >= info.count) vid.tiles.delete(t);
    picker.querySelectorAll(".tile-pick").forEach((b) => b.classList.toggle("active", vid.tiles.has(+b.dataset.tile)));
    $("vidTileInfo").textContent = `${vid.tiles.size} of ${info.count} selected · thumbnails from ${vid.tileSrc.short} @ ${vid.tileSrc.kimg}k`;
    renderVidEstimate();
  }

  function describeSources(m) {
    if (!m || !m.params) return "";
    if (m.mode === "walk") {
      const snaps = m.params.snap || [];
      const names = snaps.map((k) => runClasses(splitSnap(k)[0])).find(Boolean);
      const cls = m.params.cls == null ? "" : ` · ${esc((names && names[m.params.cls]) || `class ${m.params.cls}`)}`;
      return snaps.map(snapLabel).join(", ") + cls;
    }
    const runs = (m.params.runs || []).map((r) => (getRunByName(r) || { short: r.slice(0, 5) }).short);
    const span = runs.length > 1 ? `${runs[0]}–${runs[runs.length - 1]}` : runs[0] || "";
    return `${span} · latents ${m.params.tiles}`;
  }

  async function loadVideoGallery() {
    if (!state.group) return;
    try {
      const data = await apiJson(`/api/videos/${encodeURIComponent(state.group)}`);
      vid.videos = data.videos || [];
      vid.galleryGroup = state.group;
      renderVideoGallery();
    } catch (e) {
      $("vidGallery").innerHTML = `<div class="empty-state">Error listing videos: ${e.message}</div>`;
    }
  }

  function renderVideoGallery() {
    const sig = state.group + "|" + vid.videos.map((v) => `${v.name}:${v.mtime}`).join(",");
    if (sig === vid.gallerySig) return; // keep playing videos untouched
    vid.gallerySig = sig;
    $("vidGalleryPath").textContent = `outputs/${state.group}/videos · ${vid.videos.length}`;
    const gallery = $("vidGallery");
    if (!vid.videos.length) {
      gallery.innerHTML = `<div class="empty-state">No videos for this group yet. Render one above.</div>`;
      return;
    }
    gallery.innerHTML = vid.videos
      .map((v) => {
        const m = v.meta || {};
        const url = `/outputs/${encodeURIComponent(state.group)}/videos/${encodeURIComponent(v.name)}?v=${Math.floor(v.mtime)}`;
        const bits = [
          m.mode,
          m.width ? `${m.width}×${m.height}` : null,
          m.duration != null ? `${m.duration.toFixed(1)} s` : null,
          fmtBytes(v.size),
        ].filter(Boolean);
        const src = describeSources(m);
        return `<div class="vid-card">
          <div class="vid-media"><video src="${url}" preload="metadata" controls loop muted playsinline></video></div>
          <div class="vid-card-body">
            <div class="vid-card-title mono" title="${v.name}">${v.name}</div>
            <div class="vid-card-meta">${bits.join(" · ")}</div>
            ${src ? `<div class="vid-card-meta dim mono">${src}</div>` : ""}
            <div class="vid-card-actions">
              ${m.params ? `<button class="btn btn-sm" data-vreuse="${v.name}">Reuse settings</button>` : ""}
              <a class="btn btn-sm" href="${url}" download="${v.name}">Download</a>
              <button class="btn btn-sm" data-vdel="${v.name}">Delete</button>
            </div>
          </div>
        </div>`;
      })
      .join("");
  }

  function reuseVideo(name) {
    const v = vid.videos.find((x) => x.name === name);
    const m = v && v.meta;
    if (!m || !m.params) return;
    writeParams(vidForm(m.mode), m.params);
    if (m.mode === "walk") {
      vid.snaps = (m.params.snap || []).slice();
      vid.cls = m.params.cls == null ? "" : String(m.params.cls);
      if (vid.snaps.length) vid.walkRun = splitSnap(vid.snaps[0])[0];
    } else {
      vid.tlRuns = new Set(m.params.runs || []);
      if (m.params.tiles === "all") vid.tilesAllPending = true;
      else vid.tiles = new Set(String(m.params.tiles).split(",").map(Number));
    }
    setVidMode(m.mode);
    $("tab-video").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function deleteVideo(btn) {
    if (!btn.dataset.armed) {
      btn.dataset.armed = "1";
      btn.textContent = "Confirm delete";
      btn.classList.add("btn-danger");
      setTimeout(() => {
        delete btn.dataset.armed;
        btn.textContent = "Delete";
        btn.classList.remove("btn-danger");
      }, 3000);
      return;
    }
    try {
      await apiJson("/api/videos/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ group: state.group, name: btn.dataset.vdel }),
      });
    } catch (_) {}
    await loadVideoGallery();
  }

  function apiErrorText(e) {
    const m = String(e.message).match(/\{.*\}$/);
    try {
      const j = JSON.parse(m[0]);
      return j.error || j.message || e.message;
    } catch (_) {
      return e.message;
    }
  }

  async function startVideo() {
    const plan = videoPlan();
    if (plan.error) return;
    const body = { mode: vid.mode, group: state.group, params: plan.params };
    if (vid.mode === "walk") body.snaps = vid.snaps;
    else body.runs = [...vid.tlRuns].sort();
    try {
      await apiJson("/api/video/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      vid.wasRunning = true;
    } catch (e) {
      $("vidFormError").textContent = `Could not start: ${apiErrorText(e)}`;
    }
    await pollVideoStatus();
  }

  async function pollVideoStatus() {
    let st;
    try {
      st = await apiJson("/api/video/status");
    } catch (_) {
      return;
    }
    vid.running = !!st.running;
    const [i, n] = st.progress || [0, 0];
    const pct = n ? (100 * i) / n : 0;
    const failed = !st.running && st.exit_code != null && st.exit_code !== 0 && !st.cancelled;
    const bar = $("vidProgressBar");
    bar.style.width = `${pct}%`;
    bar.classList.toggle("failed", failed);

    let label = "idle";
    if (st.running) label = n ? `rendering · ${pct.toFixed(0)}%` : "starting";
    else if (st.cancelled) label = "cancelled";
    else if (st.exit_code === 0) label = "done";
    else if (failed) label = `failed (exit ${st.exit_code})`;
    $("vidJobState").textContent = label;

    const elapsed = st.started_at ? Math.max(0, (st.finished_at || Date.now() / 1000) - st.started_at) : 0;
    $("vidProgressText").textContent = n
      ? `${i} / ${n} frames · ${elapsed.toFixed(0)} s`
      : st.running ? `loading · ${elapsed.toFixed(0)} s` : "";
    const log = $("vidLog");
    const text = (st.lines || []).join("\n") || "No render yet.";
    if (log.textContent !== text) {
      log.textContent = text;
      log.scrollTop = log.scrollHeight;
    }
    $("vidCancelBtn").disabled = !st.running;
    renderVidEstimate();

    if (vid.wasRunning && !st.running) {
      vid.wasRunning = false;
      await loadVideoGallery();
    }
    if (st.running) {
      vid.wasRunning = true;
      if (!vid.polling) vid.polling = setInterval(pollVideoStatus, 1000);
    } else if (vid.polling) {
      clearInterval(vid.polling);
      vid.polling = null;
    }
  }

  function renderVideoTab() {
    if (vid.mode === "walk") syncVidWalk();
    else syncVidTimelapse();
    renderVidEstimate();
    if (vid.galleryGroup !== state.group) loadVideoGallery();
  }

  function bindVideoEvents() {
    $("vidModeGroup").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => setVidMode(b.dataset.vmode));
    });
    document.querySelectorAll("[data-vform]").forEach((f) => {
      f.addEventListener("input", renderVidEstimate);
      f.addEventListener("change", renderVidEstimate);
    });
    $("vidWalkRun").addEventListener("change", (e) => {
      vid.walkRun = e.target.value;
      syncVidWalk();
    });
    $("vidPklChips").addEventListener("click", (e) => {
      const b = e.target.closest("[data-snap]");
      if (!b) return;
      const k = b.dataset.snap;
      vid.snaps = vid.snaps.includes(k) ? vid.snaps.filter((x) => x !== k) : [...vid.snaps, k];
      syncVidWalk();
      renderVidEstimate();
    });
    $("vidSnapSelected").addEventListener("click", (e) => {
      const b = e.target.closest("[data-unsnap]");
      if (!b) return;
      vid.snaps = vid.snaps.filter((x) => x !== b.dataset.unsnap);
      syncVidWalk();
      renderVidEstimate();
    });
    $("vidTlRuns").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tlrun]");
      if (!b) return;
      const n = b.dataset.tlrun;
      if (vid.tlRuns.has(n)) vid.tlRuns.delete(n);
      else vid.tlRuns.add(n);
      syncVidTimelapse();
      renderVidEstimate();
    });
    $("vidTilePicker").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tile]");
      if (!b) return;
      const t = +b.dataset.tile;
      if (vid.tiles.has(t)) vid.tiles.delete(t);
      else vid.tiles.add(t);
      syncTilePicker();
    });
    $("vidTilesAll").addEventListener("click", () => {
      vid.tilesAllPending = true;
      syncTilePicker();
    });
    $("vidTilesNone").addEventListener("click", () => {
      vid.tiles.clear();
      syncTilePicker();
    });
    $("vidTileClasses").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tclass]");
      const classes = vid.tileSrc && runClasses(vid.tileSrc.run);
      if (!b || !classes) return;
      const { count, cols } = vid.tileSrc.info;
      vid.tiles = new Set(
        Array.from({ length: count }, (_, i) => i).filter((i) => tileClass(i, cols, classes.length) === +b.dataset.tclass)
      );
      syncTilePicker();
    });
    $("vidClass").addEventListener("change", (e) => {
      vid.cls = e.target.value;
      renderVidEstimate();
    });
    $("vidRenderBtn").addEventListener("click", startVideo);
    $("vidCancelBtn").addEventListener("click", async () => {
      try {
        await apiJson("/api/video/cancel", { method: "POST" });
      } catch (_) {}
      await pollVideoStatus();
    });
    $("vidGallery").addEventListener("click", (e) => {
      const reuse = e.target.closest("[data-vreuse]");
      if (reuse) return reuseVideo(reuse.dataset.vreuse);
      const del = e.target.closest("[data-vdel]");
      if (del) deleteVideo(del);
    });
  }

  // --- Expand Chart Modal ---
  function openChartModal(id) {
    const item = chartOptionsCache.get(id);
    if (!item) return;
    $("chartModalTitle").textContent = item.title;
    $("chartModal").classList.add("open");
    const body = $("chartModalBody");
    if (modalChart) modalChart.dispose();
    modalChart = echarts.init(body, null, { renderer: "canvas" });
    // Shallow copy keeps tooltip formatter functions (a JSON round-trip would drop them).
    const isLineChart = Array.isArray(item.opt.dataZoom);
    const opt = isLineChart
      ? {
          ...item.opt,
          dataZoom: [
            ...sliderZoomOptions(id, { hero: true }),
            { type: "inside", xAxisIndex: 0, filterMode: "none" },
          ],
          grid: { ...(item.opt.grid || {}), left: 56, right: 42, bottom: 68 },
        }
      : { ...item.opt };
    modalChart.setOption(opt, true);
  }

  function closeChartModal() {
    $("chartModal").classList.remove("open");
    if (modalChart) {
      modalChart.dispose();
      modalChart = null;
    }
  }

  // --- Render dispatcher ---
  function renderAll() {
    if (state.activeTab === "scalars") renderScalars();
    else if (state.activeTab === "dgap") renderDgap();
    else if (state.activeTab === "images") renderImages();
    else if (state.activeTab === "palette") loadAndRenderHue();
    else if (state.activeTab === "video") renderVideoTab();
    setTimeout(resizeVisibleCharts, 30);
  }

  // --- Event wiring ---
  function bindEvents() {
    $("toggleSidebarBtn").addEventListener("click", () => {
      $("sidebar").classList.toggle("collapsed");
      setTimeout(resizeVisibleCharts, 180);
    });

    $("groupSelect").addEventListener("change", (e) => loadGroup(e.target.value, true));

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${state.activeTab}`));
        renderAll();
      });
    });

    $("refreshBtn").addEventListener("click", () => {
      refreshGpu();
      if (state.group) loadGroup(state.group, false);
    });

    $("autoRefreshSelect").addEventListener("change", (e) => {
      state.autoRefreshSec = parseInt(e.target.value, 10) || 0;
      if (state.autoRefreshTimer) clearInterval(state.autoRefreshTimer);
      state.autoRefreshTimer = null;
      if (state.autoRefreshSec > 0) {
        state.autoRefreshTimer = setInterval(() => {
          if (state.group) loadGroup(state.group, false);
        }, state.autoRefreshSec * 1000);
      }
    });

    $("runsAllBtn").addEventListener("click", () => {
      state.selected = new Set(state.runs.map((r) => r.name));
      renderSidebar();
      renderAll();
    });
    $("runsNoneBtn").addEventListener("click", () => {
      state.selected.clear();
      renderSidebar();
      renderAll();
    });
    $("runsRecentBtn").addEventListener("click", () => {
      state.selected = new Set(state.runs.slice(-3).map((r) => r.name));
      renderSidebar();
      renderAll();
    });
    $("runFilterInput").addEventListener("input", (e) => {
      state.runFilter = e.target.value;
      renderSidebar();
    });

    $("smoothSlider").addEventListener("input", (e) => {
      state.smoothing = parseFloat(e.target.value);
      $("smoothVal").textContent = state.smoothing.toFixed(2);
      if (state.activeTab === "scalars") renderScalars();
    });

    $("xAxisGroup").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.xAxis = b.dataset.x;
        chartZooms.clear();
        $("xAxisGroup").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
        if (state.activeTab === "scalars") renderScalars();
      });
    });

    $("ignoreOutliersChk").addEventListener("change", (e) => {
      state.clipOutliers = e.target.checked;
      if (state.activeTab === "scalars") renderScalars();
    });

    $("glanceRunSelect").addEventListener("change", (e) => {
      state.glanceRun = e.target.value;
      renderGlance();
    });

    $("toggleCompareBtn").addEventListener("click", () => {
      state.compareVisible = !state.compareVisible;
      savePref("sg_compare_visible", state.compareVisible ? "1" : "0");
      renderCompareTable();
    });

    $("toggleDiagBtn").addEventListener("click", () => {
      state.diagVisible = !state.diagVisible;
      savePref("sg_diag_visible", state.diagVisible ? "1" : "0");
      renderScalars();
      if (state.diagVisible) setTimeout(resizeVisibleCharts, 30);
    });

    $("addCustomMetricBtn").addEventListener("click", () => {
      const key = $("customMetricSelect").value;
      if (!key) return;
      const id = `custom_${key.replace(/[^a-zA-Z0-9]/g, "_")}`;
      if (!state.customCharts.some((c) => c.id === id)) {
        state.customCharts.push({ id, title: key, kind: "series", custom: true, keys: [{ key, label: key, dash: "solid" }] });
        if (!state.diagVisible) {
          state.diagVisible = true;
          savePref("sg_diag_visible", "1");
        }
        renderScalars();
      }
    });

    // D-Gap controls
    $("dgapModeGroup").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.dgapMode = b.dataset.mode;
        $("dgapModeGroup").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
        renderDgap();
      });
    });
    $("dgapRightChartGroup").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.dgapRight = b.dataset.right;
        $("dgapRightChartGroup").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
        renderDgap();
      });
    });
    $("runEvalBtn").addEventListener("click", triggerEval);
    document.querySelectorAll("#tab-dgap [data-expand], #tab-palette [data-expand]").forEach((btn) => {
      btn.addEventListener("click", () => openChartModal(btn.dataset.expand));
    });
    document.querySelectorAll("#tab-dgap [data-reset-zoom]").forEach((btn) => {
      btn.addEventListener("click", () => resetChartZoom(btn.dataset.resetZoom));
    });

    // Images controls
    $("imgRunASelect").addEventListener("change", (e) => {
      state.imgRunA = e.target.value;
      syncSnapDropdown("A");
      syncImageClass();
      renderImages();
    });
    $("imgSnapASelect").addEventListener("change", (e) => {
      state.imgSnapA = e.target.value;
      renderImages();
    });
    $("snapAPrevBtn").addEventListener("click", () => stepSnap("A", -1));
    $("snapANextBtn").addEventListener("click", () => stepSnap("A", 1));

    $("imgRunBSelect").addEventListener("change", (e) => {
      state.imgRunB = e.target.value;
      syncSnapDropdown("B");
      if (state.imgRunB && state.imgViewMode === "grid") {
        state.imgViewMode = "pair";
        $("imgViewModeGroup").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x.dataset.view === "pair"));
      }
      renderImages();
    });
    $("imgSnapBSelect").addEventListener("change", (e) => {
      state.imgSnapB = e.target.value;
      renderImages();
    });
    $("snapBPrevBtn").addEventListener("click", () => stepSnap("B", -1));
    $("snapBNextBtn").addEventListener("click", () => stepSnap("B", 1));

    $("imgViewModeGroup").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.imgViewMode = b.dataset.view;
        $("imgViewModeGroup").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
        renderImages();
      });
    });

    $("imgClassSelect").addEventListener("change", (e) => {
      state.imgClass = e.target.value;
      renderImages();
    });

    $("imgColsSlider").addEventListener("input", (e) => {
      state.imgCols = parseInt(e.target.value, 10);
      $("imgColsVal").textContent = String(state.imgCols);
      renderImages();
    });

    bindVideoEvents();

    // Palette controls
    $("hueRunSelect").addEventListener("change", (e) => {
      state.hueRun = e.target.value;
      state.hueSnap = null;
      loadAndRenderHue();
    });
    $("hueSnapSelect").addEventListener("change", (e) => {
      state.hueSnap = e.target.value;
      renderHueDrift();
    });

    // Lightbox controls
    $("lbClose").addEventListener("click", closeLightbox);
    $("lbPrevTile").addEventListener("click", () => stepTile(-1));
    $("lbNextTile").addEventListener("click", () => stepTile(1));
    $("lbCompareMode").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        state.lbMode = b.dataset.lbmode;
        syncLbModeButtons();
        renderLightboxContent(true);
      });
    });
    document.querySelectorAll("#lightbox [data-zoom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const z = btn.dataset.zoom;
        if (z === "fit") fitLightbox();
        else setLightboxZoom(parseFloat(z));
        syncWipeClipToTransform();
      });
    });
    $("lbPixelBtn").addEventListener("click", () => {
      state.lbPixelated = !state.lbPixelated;
      $("lbPixelBtn").classList.toggle("btn-active", state.lbPixelated);
      $("lbStage").classList.toggle("lb-pixelated", state.lbPixelated);
    });

    // Chart modal
    $("chartModalClose").addEventListener("click", closeChartModal);
    $("chartModal").addEventListener("click", (e) => {
      if (e.target === $("chartModal")) closeChartModal();
    });

    // Global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "Escape") {
        if (state.lbOpen) closeLightbox();
        if ($("chartModal").classList.contains("open")) closeChartModal();
        return;
      }
      if (!state.lbOpen) return;

      if (e.key === "ArrowLeft") { e.preventDefault(); stepTile(-1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); stepTile(1); }
      else if (e.key === "[") { e.preventDefault(); stepSnap("A", -1); }
      else if (e.key === "]") { e.preventDefault(); stepSnap("A", 1); }
      else if (e.key === "0") { e.preventDefault(); fitLightbox(); syncWipeClipToTransform(); }
      else if (e.key === "1") { e.preventDefault(); setLightboxZoom(1); syncWipeClipToTransform(); }
      else if (e.key === "=" || e.key === "+") { e.preventDefault(); setLightboxZoom(state.lbScale * 1.3); syncWipeClipToTransform(); }
      else if (e.key === "-") { e.preventDefault(); setLightboxZoom(state.lbScale / 1.3); syncWipeClipToTransform(); }
      else if (e.code === "Space" && state.lbMode === "single" && state.imgRunB && state.imgSnapB && !state.lbPeekingB) {
        e.preventDefault();
        state.lbPeekingB = true;
        const a = $("lbImgA"), b = $("lbImgB"), tag = $("lbSingleTag");
        if (a && b) { a.style.display = "none"; b.style.display = "block"; }
        if (tag) {
          const runB = getRunByName(state.imgRunB);
          tag.textContent = `B: ${runB ? runB.short : ""} / ${state.imgSnapB}`;
        }
      }
    });

    window.addEventListener("keyup", (e) => {
      if (!state.lbOpen) return;
      if (e.code === "Space" && state.lbPeekingB) {
        state.lbPeekingB = false;
        const a = $("lbImgA"), b = $("lbImgB"), tag = $("lbSingleTag");
        if (a && b) { a.style.display = "block"; b.style.display = "none"; }
        if (tag) {
          const runA = getRunByName(state.imgRunA);
          tag.textContent = `A: ${runA ? runA.short : ""} / ${state.imgSnapA}`;
        }
      }
    });

    window.addEventListener("resize", () => {
      resizeVisibleCharts();
      if (state.lbOpen) syncWipeClipToTransform();
    });
  }

  // --- Boot ---
  async function boot() {
    bindEvents();
    await Promise.all([loadGroups(), refreshGpu(), pollEvalStatus(), pollVideoStatus()]);
    setInterval(refreshGpu, 5000);
  }

  boot();
})();
