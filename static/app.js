(() => {
  "use strict";

  const DEFAULT_THRESHOLDS = {
    min_duration_sec: 1.0,
    max_duration_sec: 12.0,
    max_clip_run_limit: 3,
    min_active_vocal_ratio: 0.60,
    enable_hf_triage: true,
    min_hf_cutoff_hz: 11500.0,
    max_hf_cutoff_hz: 0.0,
    max_pc: 2.6,
    high_f0_mode: "auto_semitone",
    high_f0_semitone_offset: 4.0,
    high_f0_hz: 370.0,
    enable_reverb_triage: false,
    max_reverb_risk_score: 60.0,
    enable_ext_score_triage: false,
    min_ext_c50_db: 10.0,
    max_ext_bad_score: 0.65,
  };

  const LABEL_BADGE_MAP = {
    "A_主力": { cls: "badge-good", text: "A_主力" },
    "B_备选": { cls: "badge-info", text: "B_备选" },
    "C_干净高音": { cls: "badge-warn", text: "C_干净高音" },
    "Trash_淘汰": { cls: "badge-danger", text: "Trash_淘汰" },
  };

  const AUTO_BADGE_MAP = {
    auto_main: { cls: "badge-good", text: "auto_main 主力池" },
    auto_watch_high: { cls: "badge-warn", text: "auto_watch_high 高音池" },
    auto_trash: { cls: "badge-danger", text: "auto_trash 硬伤隔离" },
  };

  const DEFAULT_UI_PREFS = {
    theme: "dark",
    bg_image_path: "",
    bg_overlay: 68,
    card_opacity: 86,
    glass_blur: 14,
    bg_fit: "cover",
  };

  const state = {
    tasks: [],
    activeTaskId: localStorage.getItem("audio_studio_last_task") || "",
    activeTab: "dashboard",
    taskData: null,
    stats: null,
    scanPollTimer: null,

    // Dashboard song group filtering
    groupFilterMode: "all", // "all" | "unreviewed" | "has_high"
    groupSearchText: "",

    // Blind review state
    queue: [],
    currentIndex: -1,
    anchors: [],
    activeAnchorIdx: 0,
    undoStack: [],
    sessionReviewedCount: 0,
    driftAlertShownFor: 0,
    driftRemindEvery: localStorage.getItem("audio_studio_drift_every") !== null ? Number(localStorage.getItem("audio_studio_drift_every")) : 25,
    waveformPrefetchCount: localStorage.getItem("audio_studio_prefetch_n") !== null ? Number(localStorage.getItem("audio_studio_prefetch_n")) : 3,
    autoPlayNext: localStorage.getItem("audio_studio_auto_play") !== "0",
    activeSettingsTab: "ai",
    cursorSaveTimer: null,
    focusMode: false,

    // DAW Waveform & Spectrogram Playback state
    playbackRate: Number(localStorage.getItem("audio_studio_rate")) || 1.0,
    volume: localStorage.getItem("audio_studio_vol") !== null ? Number(localStorage.getItem("audio_studio_vol")) : 1.0,
    waveViewMode: ["dual", "wave", "spec"].includes(localStorage.getItem("audio_studio_wave_view")) ? localStorage.getItem("audio_studio_wave_view") : "dual",
    specPalette: localStorage.getItem("audio_studio_spec_pal") === "ice" ? "ice" : "magma",
    specMaxHz: [12000, 16000, 20000].includes(Number(localStorage.getItem("audio_studio_spec_fmax")))
      ? Number(localStorage.getItem("audio_studio_spec_fmax"))
      : 16000,
    audioCtx: null,
    waveformCache: new Map(), // key: taskId::rel_path -> { peaks, rms, clipped, duration, spec }
    audioBlobCache: new Map(), // key: taskId::rel_path -> object URL (RAM audio cache for instant playback)
    waveformAbort: null,
    waveformDeferTimer: null,
    waveformPrefetchAbort: null,
    waveformPrefetchTimer: null,
    waveformPrefetchRunId: 0,
    clipPlaySeq: 0,
    currentWaveform: null,
    rafId: null,
    hoverRatio: null,
    hoverY: null,
    isDraggingWave: false,

    // External local acoustic scorer plugin state
    extScorerConfig: null,
    extScorePollTimer: null,

    // Export preview debounce & async export polling
    exportPreviewTimer: null,
    exportPollTimer: null,
    lastExportDir: "",

    // FIFO serialized write chain for rapid-fire 1/2/3/4 labeling & undo
    labelOpChain: Promise.resolve(),
    labelPendingOps: 0,
    taskLoadSeq: 0,
    queueLoadSeq: 0,
    stemLoadSeq: 0,
    exportPreviewSeq: 0,
    aiBatchPreviewSeq: 0,
    aiClipBusy: false,

    // Gemini AI & Stem Inspector state
    aiConfig: null,
    aiModelMode: "manual", // "manual" | "upstream"
    upstreamModels: [],
    upstreamEndpoint: "",
    aiPollTimer: null,
    uiPrefs: { ...DEFAULT_UI_PREFS },
    uiPrefsSaved: { ...DEFAULT_UI_PREFS },
    lastDarkTheme: localStorage.getItem("audio_studio_last_dark_theme") || "dark",
    stemSessions: [],
    activeStemSessionId: localStorage.getItem("audio_studio_last_stem_session") || "",
    stemItems: [],
    stemStats: null,
    stemFilterMode: "all",
    stemSortMode: "name",
    stemSearchText: "",
    stemPollTimer: null,
    stemLastUpdatedAt: "",
    lastCleanStemDir: "",
  };

  const $ = (id) => document.getElementById(id);

  // ==================== Utilities ====================

  function toast(msg, type = "info", durationMs = 3200) {
    const container = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast toast-${type}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, durationMs);
  }

  async function api(url, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json" },
      ...options,
    };
    const resp = await fetch(url, opts);
    let data = {};
    try {
      data = await resp.json();
    } catch (_) {}
    if (!resp.ok) {
      const detail = data.detail || `HTTP ${resp.status}`;
      throw new Error(detail);
    }
    return data;
  }

  function fmtMin(sec) {
    const m = (Number(sec) || 0) / 60.0;
    return `${m.toFixed(2)} 分钟`;
  }

  function fmtSec(sec) {
    return `${(Number(sec) || 0).toFixed(2)} s`;
  }

  function fmtClock(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${String(m).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  let _confirmResolver = null;
  function studioConfirm({ title = "请确认操作", message = "", sub = "", okText = "确认", danger = false } = {}) {
    return new Promise((resolve) => {
      if (_confirmResolver) {
        _confirmResolver(false);
        _confirmResolver = null;
      }
      _confirmResolver = resolve;
      $("confirmTitle").innerHTML = `<svg class="ico ${danger ? "ico-danger" : "ico-warn"}"><use href="#ico-alert"/></svg><span>${escapeHtml(title)}</span>`;
      $("confirmMessage").textContent = message;
      const subEl = $("confirmSub");
      if (sub) {
        subEl.textContent = sub;
        subEl.classList.remove("hidden");
      } else {
        subEl.classList.add("hidden");
      }
      const okBtn = $("btnOkConfirm");
      okBtn.textContent = okText;
      okBtn.className = `btn btn-sm ${danger ? "btn-danger-solid" : "btn-primary"}`;
      $("confirmModal").classList.remove("hidden");
      okBtn.focus();
    });
  }

  function resolveStudioConfirm(val) {
    $("confirmModal").classList.add("hidden");
    const r = _confirmResolver;
    _confirmResolver = null;
    if (r) r(Boolean(val));
  }

  async function openLocalFolder(targetPath) {
    const p = String(targetPath || "").trim();
    if (!p) {
      toast("目录路径为空", "warn");
      return;
    }
    try {
      await api("/api/open_folder", { method: "POST", body: JSON.stringify({ path: p }) });
    } catch (err) {
      toast(`打开文件夹失败: ${err.message}`, "error", 4000);
    }
  }

  function enqueueLabelOp(fn) {
    const run = state.labelOpChain.then(() => fn());
    state.labelOpChain = run.catch(() => {});
    return run;
  }

  function hfTierLabel(hf) {
    if (hf <= 11500) return "闷源 (<=11.5k)";
    if (hf <= 14000) return "偏低 (11.5~14k)";
    if (hf <= 16000) return "直播 AAC (14~16k)";
    return "满带宽 (>16k)";
  }

  function renderBarChart(container, rows) {
    const total = rows.reduce((s, r) => s + (r.value || 0), 0);
    if (!rows.length) {
      container.innerHTML = `<div class="hint-text">暂无数据</div>`;
      return;
    }
    container.innerHTML = rows
      .map((r) => {
        const pct = total > 0 ? Math.min(100, (r.value / total) * 100) : 0;
        return `
          <div class="bar-row">
            <div class="bar-row-head">
              <span class="bar-label" title="${escapeHtml(r.label)}">${escapeHtml(r.label)}</span>
              <span class="bar-val">${escapeHtml(r.text)}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${r.fillClass || ""}" style="width:${pct.toFixed(1)}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderStackedBar(trackEl, legendEl, segments) {
    const total = segments.reduce((s, seg) => s + (seg.value || 0), 0);
    if (total <= 0) {
      trackEl.innerHTML = "";
      if (legendEl) legendEl.innerHTML = `<span class="legend-item">暂无数据</span>`;
      return;
    }
    trackEl.innerHTML = segments
      .filter((s) => (s.value || 0) > 0)
      .map((s) => {
        const pct = (s.value / total) * 100;
        return `<div class="stacked-seg ${s.cls}" style="width:${pct.toFixed(2)}%" title="${escapeHtml(s.label)}: ${pct.toFixed(1)}%"></div>`;
      })
      .join("");

    if (legendEl) {
      legendEl.innerHTML = segments
        .filter((s) => (s.value || 0) > 0 || s.alwaysShow)
        .map((s) => {
          const pct = total > 0 ? (s.value / total) * 100 : 0;
          return `
            <span class="legend-item">
              <span class="legend-dot ${s.cls}"></span>
              <span>${escapeHtml(s.label)} ${pct.toFixed(1)}%</span>
            </span>
          `;
        })
        .join("");
    }
  }

  // ==================== Audio Engine & DAW Canvas Waveform ====================

  const clipAudio = $("clipAudio");
  const anchorAudio = $("anchorAudio");
  const waveformCanvas = $("waveformCanvas");
  const waveformStage = $("waveformStage");
  const waveformHoverTip = $("waveformHoverTip");

  function applyAudioSettings() {
    const rate = [1, 1.25, 1.5].includes(state.playbackRate) ? state.playbackRate : 1.0;
    const vol = Math.max(0, Math.min(1, Number.isFinite(state.volume) ? state.volume : 1.0));
    clipAudio.playbackRate = rate;
    clipAudio.preservesPitch = true;
    clipAudio.volume = vol;
    anchorAudio.volume = vol;
    $("volSlider").value = String(vol);
    document.querySelectorAll(".speed-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.rate) === rate);
    });
  }

  function getAudioContext() {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) state.audioCtx = new Ctx();
    }
    return state.audioCtx;
  }

  function stopWaveformRaf() {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  function startWaveformRaf() {
    stopWaveformRaf();
    const tick = () => {
      updateDawTimeDisplay();
      drawWaveform();
      if (!clipAudio.paused && !clipAudio.ended) {
        state.rafId = requestAnimationFrame(tick);
      } else {
        state.rafId = null;
      }
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function updateDawTimeDisplay() {
    const item = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
    const dur =
      Number.isFinite(clipAudio.duration) && clipAudio.duration > 0
        ? clipAudio.duration
        : item
        ? Number(item.duration_sec || 0)
        : 0;
    const cur = Number.isFinite(clipAudio.currentTime) ? clipAudio.currentTime : 0;
    $("dawTimeDisplay").textContent = `${fmtClock(cur)} / ${fmtClock(dur)}`;
  }

  // -------------------- Pure-JS Radix-2 FFT Log-Frequency Spectrogram --------------------
  const SPEC_FFT_N = 1024;
  const SPEC_HANN = new Float32Array(SPEC_FFT_N);
  const SPEC_REV = new Uint16Array(SPEC_FFT_N);
  const SPEC_COS = new Float32Array(SPEC_FFT_N >> 1);
  const SPEC_SIN = new Float32Array(SPEC_FFT_N >> 1);
  (() => {
    const bits = Math.round(Math.log2(SPEC_FFT_N));
    for (let i = 0; i < SPEC_FFT_N; i++) {
      SPEC_HANN[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (SPEC_FFT_N - 1)));
      let r = 0;
      for (let b = 0; b < bits; b++) r = (r << 1) | ((i >> b) & 1);
      SPEC_REV[i] = r;
    }
    for (let i = 0; i < (SPEC_FFT_N >> 1); i++) {
      const ang = (-2 * Math.PI * i) / SPEC_FFT_N;
      SPEC_COS[i] = Math.cos(ang);
      SPEC_SIN[i] = Math.sin(ang);
    }
  })();

  const SPEC_LUTS = (() => {
    const makeLut = (stops) => {
      const lut = new Uint8ClampedArray(256 * 3);
      for (let i = 0; i < 256; i++) {
        const t = i / 255;
        let s0 = stops[0];
        let s1 = stops[stops.length - 1];
        for (let k = 0; k < stops.length - 1; k++) {
          if (t >= stops[k][0] && t <= stops[k + 1][0]) {
            s0 = stops[k];
            s1 = stops[k + 1];
            break;
          }
        }
        const f = s1[0] > s0[0] ? (t - s0[0]) / (s1[0] - s0[0]) : 0;
        lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * f);
        lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * f);
        lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * f);
      }
      return lut;
    };
    return {
      magma: makeLut([
        [0.0, [7, 7, 14]],
        [0.2, [36, 15, 76]],
        [0.42, [116, 31, 129]],
        [0.64, [202, 62, 114]],
        [0.83, [247, 136, 70]],
        [1.0, [252, 246, 186]],
      ]),
      ice: makeLut([
        [0.0, [6, 10, 18]],
        [0.24, [14, 38, 74]],
        [0.48, [14, 104, 152]],
        [0.72, [45, 202, 224]],
        [0.9, [158, 244, 240]],
        [1.0, [245, 255, 255]],
      ]),
    };
  })();

  function computeSpectrogramFromAudioBuffer(decoded, targetMaxHz = state.specMaxHz) {
    const sr = decoded.sampleRate || 40000;
    const len = decoded.length;
    if (len < 256) return null;
    const nCh = decoded.numberOfChannels;
    let mono;
    if (nCh === 1) {
      mono = decoded.getChannelData(0);
    } else {
      const c0 = decoded.getChannelData(0);
      const c1 = decoded.getChannelData(1);
      mono = new Float32Array(len);
      for (let i = 0; i < len; i++) mono[i] = 0.5 * (c0[i] + c1[i]);
    }

    const nt = 160;
    const nf = 56;
    const fMin = 100;
    const reqMax = [12000, 16000, 20000].includes(Number(targetMaxHz)) ? Number(targetMaxHz) : 16000;
    const fMax = Math.min(reqMax, sr * 0.495);
    const halfN = SPEC_FFT_N >> 1;
    const logMin = Math.log(fMin);
    const logMax = Math.log(fMax);

    // Precompute FFT bin spans for each log-spaced row
    const bStart = new Int32Array(nf);
    const bEnd = new Int32Array(nf);
    for (let bi = 0; bi < nf; bi++) {
      const f0 = Math.exp(logMin + ((logMax - logMin) * bi) / nf);
      const f1 = Math.exp(logMin + ((logMax - logMin) * (bi + 1)) / nf);
      const i0 = Math.max(1, Math.min(halfN - 1, Math.floor((f0 * SPEC_FFT_N) / sr)));
      const i1 = Math.max(i0, Math.min(halfN - 1, Math.ceil((f1 * SPEC_FFT_N) / sr)));
      bStart[bi] = i0;
      bEnd[bi] = i1;
    }

    const re = new Float32Array(SPEC_FFT_N);
    const im = new Float32Array(SPEC_FFT_N);
    const dbGrid = new Float32Array(nf * nt);
    const sampleVals = [];

    for (let t = 0; t < nt; t++) {
      const start = Math.floor(((t + 0.5) / nt) * len) - halfN;
      for (let k = 0; k < SPEC_FFT_N; k++) {
        const idx = start + k;
        const s = idx >= 0 && idx < len ? mono[idx] : 0;
        const rev = SPEC_REV[k];
        re[rev] = s * SPEC_HANN[k];
        im[rev] = 0;
      }
      // In-place Cooley-Tukey Radix-2 FFT
      for (let size = 2; size <= SPEC_FFT_N; size <<= 1) {
        const half = size >> 1;
        const step = SPEC_FFT_N / size;
        for (let i = 0; i < SPEC_FFT_N; i += size) {
          let tw = 0;
          for (let j = 0; j < half; j++) {
            const u = i + j;
            const v = u + half;
            const wr = SPEC_COS[tw];
            const wi = SPEC_SIN[tw];
            const tr = wr * re[v] - wi * im[v];
            const ti = wr * im[v] + wi * re[v];
            re[v] = re[u] - tr;
            im[v] = im[u] - ti;
            re[u] += tr;
            im[u] += ti;
            tw += step;
          }
        }
      }
      for (let bi = 0; bi < nf; bi++) {
        let maxP = 1e-18;
        const sB = bStart[bi];
        const eB = bEnd[bi];
        for (let b = sB; b <= eB; b++) {
          const p = re[b] * re[b] + im[b] * im[b];
          if (p > maxP) maxP = p;
        }
        const db = 10 * Math.log10(maxP);
        dbGrid[bi * nt + t] = db;
        if (((bi + t) & 3) === 0) sampleVals.push(db);
      }
    }

    sampleVals.sort((a, b) => a - b);
    const p99 = sampleVals.length ? sampleVals[Math.min(sampleVals.length - 1, Math.floor(sampleVals.length * 0.992))] : 0;
    const floorDb = p99 - 62.0;
    const data = new Uint8Array(nf * nt);
    for (let i = 0; i < dbGrid.length; i++) {
      const norm = (dbGrid[i] - floorDb) / 62.0;
      data[i] = norm <= 0 ? 0 : norm >= 1 ? 255 : Math.round(norm * 255);
    }
    return { data, nf, nt, fMin, fMax, offscreen: {} };
  }

  function getSpecOffscreen(spec, palName) {
    if (!spec) return null;
    if (spec.offscreen[palName]) return spec.offscreen[palName];
    const off = document.createElement("canvas");
    off.width = spec.nt;
    off.height = spec.nf;
    const octx = off.getContext("2d");
    const img = octx.createImageData(spec.nt, spec.nf);
    const lut = SPEC_LUTS[palName] || SPEC_LUTS.magma;
    const src = spec.data;
    for (let f = 0; f < spec.nf; f++) {
      const dstRow = (spec.nf - 1 - f) * spec.nt;
      const srcRow = f * spec.nt;
      for (let t = 0; t < spec.nt; t++) {
        const v = src[srcRow + t];
        const di = (dstRow + t) * 4;
        img.data[di] = lut[v * 3];
        img.data[di + 1] = lut[v * 3 + 1];
        img.data[di + 2] = lut[v * 3 + 2];
        img.data[di + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    spec.offscreen[palName] = off;
    return off;
  }

  function syncWaveViewControls() {
    const mode = state.waveViewMode || "dual";
    if (waveformStage) {
      waveformStage.classList.toggle("mode-wave", mode === "wave");
    }
    document.querySelectorAll(".daw-view-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.wview === mode);
    });
    const palBtn = $("btnSpecPalette");
    if (palBtn) {
      palBtn.textContent = state.specPalette === "ice" ? "冰蓝" : "Magma";
      palBtn.classList.toggle("hidden", mode === "wave");
    }
    const maxPills = $("dawSpecMaxPills");
    if (maxPills) {
      maxPills.classList.toggle("hidden", mode === "wave");
      maxPills.querySelectorAll(".daw-specmax-btn").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.fmax) === Number(state.specMaxHz));
      });
    }
  }

  function setSpecMaxHz(hz) {
    const num = Number(hz);
    if (![12000, 16000, 20000].includes(num)) return;
    if (state.specMaxHz === num) return;
    state.specMaxHz = num;
    localStorage.setItem("audio_studio_spec_fmax", String(num));
    syncWaveViewControls();
    // Clear only waveform/spec cache; keep RAM audioBlobCache so re-decode is instant (~15ms)
    state.waveformCache.clear();
    const curItem = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
    if (curItem && curItem.rel_path && state.activeTaskId) {
      const url = `/api/tasks/${encodeURIComponent(state.activeTaskId)}/audio?rel_path=${encodeURIComponent(curItem.rel_path)}`;
      loadWaveformForClip(state.activeTaskId, curItem.rel_path, url, state.currentIndex, 0);
    }
  }

  function setWaveViewMode(mode) {
    if (!["dual", "wave", "spec"].includes(mode)) return;
    state.waveViewMode = mode;
    localStorage.setItem("audio_studio_wave_view", mode);
    syncWaveViewControls();
    requestAnimationFrame(() => drawWaveform());
  }

  function drawWaveform() {
    if (!waveformCanvas || !waveformStage) return;
    const rect = waveformStage.getBoundingClientRect();
    if (rect.width <= 10 || rect.height <= 10) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (waveformCanvas.width !== w || waveformCanvas.height !== h) {
      waveformCanvas.width = w;
      waveformCanvas.height = h;
    }

    const ctx = waveformCanvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const rulerH = 16;
    const viewMode = state.waveViewMode || "dual";
    const showWave = viewMode === "dual" || viewMode === "wave";
    const showSpec = viewMode === "dual" || viewMode === "spec";
    const waveTop = rulerH;
    const waveH = viewMode === "dual" ? Math.round((height - rulerH) * 0.34) : height - rulerH;
    const midY = waveTop + waveH / 2;
    const specTop = viewMode === "dual" ? waveTop + waveH + 1 : rulerH;
    const specH = Math.max(0, height - specTop);

    const theme = document.documentElement.dataset.theme || "dark";
    const wfPalette =
      theme === "light"
        ? {
            floor: "#f8f9fb",
            rulerBg: "#eff1f5",
            rulerLine: "rgba(9, 9, 11, 0.08)",
            gridLine: "rgba(9, 9, 11, 0.055)",
            tickLine: "rgba(9, 9, 11, 0.18)",
            rulerText: "#71717a",
            silFill: "rgba(113, 113, 122, 0.1)",
            silLine: "rgba(113, 113, 122, 0.34)",
            centerAxis: "rgba(9, 9, 11, 0.11)",
            subAxis: "rgba(9, 9, 11, 0.05)",
            playedPeak0: "rgba(2, 132, 199, 0.34)",
            playedPeak1: "rgba(5, 150, 105, 0.34)",
            playedRms0: "#0284c7",
            playedRms1: "#059669",
            unplayedPeak: "rgba(113, 113, 122, 0.24)",
            unplayedRms: "rgba(82, 82, 91, 0.56)",
            clipPeakP: "rgba(225, 29, 72, 0.48)",
            clipPeakU: "rgba(225, 29, 72, 0.32)",
            clipRmsP: "#e11d48",
            clipRmsU: "rgba(225, 29, 72, 0.78)",
            clipCap: "#e11d48",
            hoverLine: "rgba(24, 24, 27, 0.35)",
            playhead: "#18181b",
            playheadGlow: "rgba(2, 132, 199, 0.75)",
            playheadCap: "#0284c7",
          }
        : theme === "warm"
        ? {
            floor: "#0c0a09",
            rulerBg: "#141210",
            rulerLine: "rgba(255, 240, 220, 0.08)",
            gridLine: "rgba(255, 240, 220, 0.05)",
            tickLine: "rgba(255, 240, 220, 0.16)",
            rulerText: "#8a7f72",
            silFill: "rgba(185, 175, 162, 0.075)",
            silLine: "rgba(185, 175, 162, 0.24)",
            centerAxis: "rgba(255, 240, 220, 0.08)",
            subAxis: "rgba(255, 240, 220, 0.04)",
            playedPeak0: "rgba(245, 158, 11, 0.4)",
            playedPeak1: "rgba(16, 185, 129, 0.38)",
            playedRms0: "#fbbf24",
            playedRms1: "#34d399",
            unplayedPeak: "rgba(138, 127, 114, 0.32)",
            unplayedRms: "rgba(185, 175, 162, 0.54)",
            clipPeakP: "rgba(244, 63, 94, 0.55)",
            clipPeakU: "rgba(244, 63, 94, 0.35)",
            clipRmsP: "#fb7185",
            clipRmsU: "rgba(244, 63, 94, 0.85)",
            clipCap: "#f43f5e",
            hoverLine: "rgba(245, 239, 230, 0.45)",
            playhead: "#f5efe6",
            playheadGlow: "rgba(245, 158, 11, 0.8)",
            playheadCap: "#f59e0b",
          }
        : {
            floor: theme === "oled" ? "#000000" : "#060608",
            rulerBg: theme === "oled" ? "#08080a" : "#0b0b0e",
            rulerLine: "rgba(255, 255, 255, 0.06)",
            gridLine: "rgba(255, 255, 255, 0.045)",
            tickLine: "rgba(255, 255, 255, 0.14)",
            rulerText: "#71717a",
            silFill: "rgba(161, 161, 170, 0.075)",
            silLine: "rgba(161, 161, 170, 0.22)",
            centerAxis: "rgba(255, 255, 255, 0.065)",
            subAxis: "rgba(255, 255, 255, 0.035)",
            playedPeak0: "rgba(56, 189, 248, 0.38)",
            playedPeak1: "rgba(16, 185, 129, 0.38)",
            playedRms0: "#38bdf8",
            playedRms1: "#34d399",
            unplayedPeak: "rgba(113, 113, 122, 0.32)",
            unplayedRms: "rgba(161, 161, 170, 0.56)",
            clipPeakP: "rgba(244, 63, 94, 0.55)",
            clipPeakU: "rgba(244, 63, 94, 0.35)",
            clipRmsP: "#fb7185",
            clipRmsU: "rgba(244, 63, 94, 0.85)",
            clipCap: "#f43f5e",
            hoverLine: "rgba(244, 244, 245, 0.45)",
            playhead: "#f4f4f5",
            playheadGlow: "rgba(56, 189, 248, 0.85)",
            playheadCap: "#38bdf8",
          };

    ctx.fillStyle = wfPalette.floor;
    ctx.fillRect(0, 0, width, height);

    // Top time ruler strip
    ctx.fillStyle = wfPalette.rulerBg;
    ctx.fillRect(0, 0, width, rulerH);
    ctx.strokeStyle = wfPalette.rulerLine;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rulerH + 0.5);
    ctx.lineTo(width, rulerH + 0.5);
    ctx.stroke();

    const item = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
    const dur =
      Number.isFinite(clipAudio.duration) && clipAudio.duration > 0
        ? clipAudio.duration
        : state.currentWaveform?.duration || (item ? Number(item.duration_sec || 0) : 0);

    const wf = state.currentWaveform;

    // Spectrogram layer (drawn first so grid/playhead render cleanly above it)
    if (showSpec && specH > 12) {
      ctx.fillStyle = "#07070e";
      ctx.fillRect(0, specTop, width, specH);
      if (wf && wf.spec) {
        const off = getSpecOffscreen(wf.spec, state.specPalette);
        if (off) {
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(off, 0, specTop, width, specH);
        }
        // Subtle frequency reference gridlines & compact left-edge labels
        const logMin = Math.log(wf.spec.fMin);
        const logMax = Math.log(wf.spec.fMax);
        const freqTicks = [200, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000];
        ctx.font = '9.5px "Cascadia Code", Consolas, monospace';
        ctx.textBaseline = "middle";
        for (const fq of freqTicks) {
          if (fq >= wf.spec.fMax * 0.96) continue;
          const r = (Math.log(fq) - logMin) / (logMax - logMin);
          const y = specTop + specH * (1 - r);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
          ctx.beginPath();
          ctx.moveTo(0, Math.round(y) + 0.5);
          ctx.lineTo(width, Math.round(y) + 0.5);
          ctx.stroke();
          const lbl = fq >= 1000 ? `${fq / 1000}k` : `${fq}`;
          ctx.fillStyle = "rgba(0, 0, 0, 0.58)";
          ctx.fillRect(3, y - 6, lbl.length > 2 ? 26 : 22, 12);
          ctx.fillStyle = "rgba(241, 245, 249, 0.85)";
          ctx.fillText(lbl, 5, y);
        }
        // Top-right ceiling badge
        const ceilLbl = `上限 ${(wf.spec.fMax / 1000).toFixed(wf.spec.fMax >= 10000 ? 0 : 1)}kHz`;
        const ceilW = ctx.measureText(ceilLbl).width + 8;
        ctx.fillStyle = "rgba(0, 0, 0, 0.62)";
        ctx.fillRect(width - ceilW - 4, specTop + 3, ceilW, 13);
        ctx.fillStyle = "rgba(186, 230, 253, 0.92)";
        ctx.fillText(ceilLbl, width - ceilW, specTop + 9.5);
      }
      if (viewMode === "dual") {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
        ctx.beginPath();
        ctx.moveTo(0, specTop - 0.5);
        ctx.lineTo(width, specTop - 0.5);
        ctx.stroke();
      }
    }

    // Time grid ticks & ruler labels
    if (dur > 0) {
      const targetTicks = Math.max(2, Math.floor(width / 76));
      const rawStep = dur / targetTicks;
      const niceSteps = [0.5, 1, 2, 5, 10, 15, 30];
      const tickStep = niceSteps.find((s) => s >= rawStep) || Math.ceil(rawStep);

      ctx.font = '10px "Cascadia Code", Consolas, monospace';
      ctx.textBaseline = "middle";
      for (let t = tickStep; t < dur - tickStep * 0.15; t += tickStep) {
        const tx = Math.round((t / dur) * width) + 0.5;
        ctx.strokeStyle = showSpec ? "rgba(255, 255, 255, 0.09)" : wfPalette.gridLine;
        ctx.beginPath();
        ctx.moveTo(tx, rulerH);
        ctx.lineTo(tx, height);
        ctx.stroke();

        ctx.strokeStyle = wfPalette.tickLine;
        ctx.beginPath();
        ctx.moveTo(tx, rulerH - 4);
        ctx.lineTo(tx, rulerH);
        ctx.stroke();

        ctx.fillStyle = wfPalette.rulerText;
        const label = tickStep < 1 ? `${t.toFixed(1)}s` : `${Math.round(t)}s`;
        ctx.fillText(label, tx + 3, rulerH / 2);
      }
    }

    // Waveform section (dual top strip or full wave mode)
    if (showWave) {
      if (item && dur > 0) {
        const leadRatio = Math.min(1, Math.max(0, Number(item.lead_silence_sec || 0) / dur));
        const trailRatio = Math.min(1, Math.max(0, Number(item.trail_silence_sec || 0) / dur));
        ctx.fillStyle = wfPalette.silFill;
        if (leadRatio > 0.003) {
          const lx = width * leadRatio;
          ctx.fillRect(0, waveTop, lx, waveH);
          ctx.strokeStyle = wfPalette.silLine;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(Math.round(lx) + 0.5, waveTop);
          ctx.lineTo(Math.round(lx) + 0.5, waveTop + waveH);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        if (trailRatio > 0.003) {
          const rx = width * (1 - trailRatio);
          ctx.fillRect(rx, waveTop, width - rx, waveH);
          ctx.strokeStyle = wfPalette.silLine;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(Math.round(rx) + 0.5, waveTop);
          ctx.lineTo(Math.round(rx) + 0.5, waveTop + waveH);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      ctx.strokeStyle = wfPalette.centerAxis;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Math.round(midY) + 0.5);
      ctx.lineTo(width, Math.round(midY) + 0.5);
      ctx.stroke();

      if (viewMode === "wave") {
        ctx.strokeStyle = wfPalette.subAxis;
        [waveTop + waveH * 0.25, waveTop + waveH * 0.75].forEach((y) => {
          ctx.beginPath();
          ctx.moveTo(0, Math.round(y) + 0.5);
          ctx.lineTo(width, Math.round(y) + 0.5);
          ctx.stroke();
        });
      }

      const curTime = Number.isFinite(clipAudio.currentTime) ? clipAudio.currentTime : 0;
      const playRatio = dur > 0 ? Math.max(0, Math.min(1, curTime / dur)) : 0;
      const playX = playRatio * width;

      if (wf && wf.peaks && wf.peaks.length > 0) {
        const bins = wf.peaks.length;
        const step = width / bins;
        const barW = Math.max(1.25, step * 0.72);
        const maxAmpH = waveH * 0.44;

        const playedPeakGrad = ctx.createLinearGradient(0, 0, width, 0);
        playedPeakGrad.addColorStop(0, wfPalette.playedPeak0);
        playedPeakGrad.addColorStop(1, wfPalette.playedPeak1);

        const playedRmsGrad = ctx.createLinearGradient(0, 0, width, 0);
        playedRmsGrad.addColorStop(0, wfPalette.playedRms0);
        playedRmsGrad.addColorStop(1, wfPalette.playedRms1);

        for (let i = 0; i < bins; i++) {
          const x = i * step;
          const peakAmp = Math.max(0.02, wf.peaks[i]);
          const rmsAmp = wf.rms ? Math.max(0.015, Math.min(peakAmp, wf.rms[i] * 1.25)) : peakAmp * 0.62;
          const peakH = peakAmp * maxAmpH;
          const rmsH = rmsAmp * maxAmpH;
          const isPlayed = x <= playX;
          const isClipped = wf.clipped && wf.clipped[i] === 1;

          ctx.fillStyle = isClipped
            ? (isPlayed ? wfPalette.clipPeakP : wfPalette.clipPeakU)
            : (isPlayed ? playedPeakGrad : wfPalette.unplayedPeak);
          ctx.fillRect(x, midY - peakH, barW, peakH * 2);

          ctx.fillStyle = isClipped
            ? (isPlayed ? wfPalette.clipRmsP : wfPalette.clipRmsU)
            : (isPlayed ? playedRmsGrad : wfPalette.unplayedRms);
          ctx.fillRect(x, midY - rmsH, barW, rmsH * 2);

          if (isClipped) {
            ctx.fillStyle = wfPalette.clipCap;
            ctx.fillRect(x, waveTop + 1, barW, 2);
            ctx.fillRect(x, waveTop + waveH - 3, barW, 2);
          }
        }
      }
    }

    const curTime = Number.isFinite(clipAudio.currentTime) ? clipAudio.currentTime : 0;
    const playRatio = dur > 0 ? Math.max(0, Math.min(1, curTime / dur)) : 0;
    const playX = playRatio * width;

    // Hover Hairline across full height (both waveform + spectrogram)
    if (state.hoverRatio !== null) {
      const hx = Math.round(state.hoverRatio * width) + 0.5;
      ctx.strokeStyle = wfPalette.hoverLine;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, rulerH);
      ctx.lineTo(hx, height);
      ctx.stroke();
    }

    // Playhead Needle + Top Triangle Cap across full height
    if (dur > 0) {
      ctx.strokeStyle = showSpec ? "#ffffff" : wfPalette.playhead;
      ctx.lineWidth = 1.5;
      ctx.shadowColor = wfPalette.playheadGlow;
      ctx.shadowBlur = 7;
      ctx.beginPath();
      ctx.moveTo(playX, rulerH);
      ctx.lineTo(playX, height);
      ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = wfPalette.playheadCap;
      ctx.beginPath();
      ctx.moveTo(playX - 4.5, 2);
      ctx.lineTo(playX + 4.5, 2);
      ctx.lineTo(playX, 11);
      ctx.closePath();
      ctx.fill();
    }

    ctx.restore();
  }

  function cacheAudioBlob(cacheKey, blobUrl) {
    if (!cacheKey || !blobUrl) return;
    if (state.audioBlobCache.has(cacheKey)) {
      const existing = state.audioBlobCache.get(cacheKey);
      if (existing !== blobUrl) {
        try {
          URL.revokeObjectURL(existing);
        } catch (_) {}
      }
      state.audioBlobCache.delete(cacheKey);
    } else if (state.audioBlobCache.size >= 32) {
      for (const [k, url] of state.audioBlobCache.entries()) {
        if (clipAudio.src === url) continue;
        state.audioBlobCache.delete(k);
        try {
          URL.revokeObjectURL(url);
        } catch (_) {}
        break;
      }
    }
    state.audioBlobCache.set(cacheKey, blobUrl);
  }

  function clearAudioBlobCache() {
    try {
      clipAudio.pause();
      clipAudio.removeAttribute("src");
      clipAudio.load();
    } catch (_) {}
    for (const url of state.audioBlobCache.values()) {
      try {
        URL.revokeObjectURL(url);
      } catch (_) {}
    }
    state.audioBlobCache.clear();
  }

  function cacheWaveformEntry(cacheKey, entry) {
    if (state.waveformCache.has(cacheKey)) {
      state.waveformCache.delete(cacheKey);
    } else if (state.waveformCache.size >= 80) {
      const oldestKey = state.waveformCache.keys().next().value;
      state.waveformCache.delete(oldestKey);
    }
    state.waveformCache.set(cacheKey, entry);
  }

  async function decodeWaveformEntry(audioUrl, signal, cacheKey = "") {
    const fetchUrl = cacheKey && state.audioBlobCache.has(cacheKey) ? state.audioBlobCache.get(cacheKey) : audioUrl;
    const resp = await fetch(fetchUrl, { signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const buf = await resp.arrayBuffer();
    if (signal && signal.aborted) return null;

    // Create RAM Blob URL BEFORE decodeAudioData detaches `buf` so <audio> plays instantly
    if (cacheKey && !state.audioBlobCache.has(cacheKey)) {
      try {
        const blobUrl = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
        cacheAudioBlob(cacheKey, blobUrl);
      } catch (_) {}
    }

    const audioCtx = getAudioContext();
    if (!audioCtx) return null;

    const decoded = await audioCtx.decodeAudioData(buf);
    if (signal && signal.aborted) return null;

    const bins = 360;
    const peaks = new Float32Array(bins);
    const rmsSum = new Float32Array(bins);
    const rmsCnt = new Uint32Array(bins);
    const clipped = new Uint8Array(bins);
    const nCh = decoded.numberOfChannels;
    const len = decoded.length;
    const step = Math.max(1, Math.floor(len / bins));

    for (let ch = 0; ch < nCh; ch++) {
      const data = decoded.getChannelData(ch);
      for (let b = 0; b < bins; b++) {
        const start = b * step;
        const end = b === bins - 1 ? len : Math.min(len, start + step);
        let maxAbs = peaks[b];
        let clipFlag = clipped[b];
        let sq = 0;
        let cnt = 0;
        const stride = end - start > 4096 ? 2 : 1;
        for (let j = start; j < end; j += stride) {
          const s = data[j];
          const v = Math.abs(s);
          if (v > maxAbs) maxAbs = v;
          if (v >= 0.9885) clipFlag = 1;
          sq += s * s;
          cnt += 1;
        }
        peaks[b] = maxAbs;
        rmsSum[b] += sq;
        rmsCnt[b] += cnt;
        clipped[b] = clipFlag;
      }
    }

    const rms = new Float32Array(bins);
    for (let b = 0; b < bins; b++) {
      rms[b] = rmsCnt[b] > 0 ? Math.sqrt(rmsSum[b] / rmsCnt[b]) : 0;
    }

    const spec = computeSpectrogramFromAudioBuffer(decoded, state.specMaxHz);
    return { peaks, rms, clipped, duration: decoded.duration, spec };
  }

  function cancelWaveformPrefetch() {
    state.waveformPrefetchRunId += 1;
    if (state.waveformPrefetchTimer) {
      clearTimeout(state.waveformPrefetchTimer);
      state.waveformPrefetchTimer = null;
    }
    if (state.waveformPrefetchAbort) {
      state.waveformPrefetchAbort.abort();
      state.waveformPrefetchAbort = null;
    }
  }

  function schedulePrefetchUpcoming(taskId, fromIdx, count = 3, delayMs = 45) {
    cancelWaveformPrefetch();
    if (!taskId || fromIdx < 0 || !state.queue.length || count <= 0) return;
    const runId = state.waveformPrefetchRunId;
    state.waveformPrefetchTimer = setTimeout(() => {
      state.waveformPrefetchTimer = null;
      if (runId !== state.waveformPrefetchRunId || state.activeTaskId !== taskId) return;
      prefetchUpcomingWaveforms(taskId, fromIdx, count, runId);
    }, delayMs);
  }

  async function prefetchUpcomingWaveforms(taskId, fromIdx, count = 3, existingRunId = null) {
    if (!taskId || fromIdx < 0 || !state.queue.length) return;
    let runId = existingRunId;
    if (runId === null) {
      cancelWaveformPrefetch();
      runId = state.waveformPrefetchRunId;
    }
    const controller = new AbortController();
    state.waveformPrefetchAbort = controller;

    // Prefetch next `count` clips AND the first clip of the next song_group (for instant "下一组" jump)
    const targetIndices = [];
    for (let offset = 1; offset <= count; offset++) {
      const tIdx = fromIdx + offset;
      if (tIdx < state.queue.length) targetIndices.push(tIdx);
    }
    const curGroup = (state.queue[fromIdx] && state.queue[fromIdx].song_group) || "";
    if (curGroup) {
      for (let i = fromIdx + 1; i < state.queue.length; i++) {
        if ((state.queue[i].song_group || "") !== curGroup) {
          if (!targetIndices.includes(i)) targetIndices.push(i);
          break;
        }
      }
    }

    for (const targetIdx of targetIndices) {
      if (runId !== state.waveformPrefetchRunId || state.activeTaskId !== taskId) return;
      const nextIt = state.queue[targetIdx];
      if (!nextIt || !nextIt.rel_path) continue;
      const cacheKey = `${taskId}::${nextIt.rel_path}`;
      if (state.waveformCache.has(cacheKey) && state.audioBlobCache.has(cacheKey)) continue;

      const waveUrl = `/api/tasks/${encodeURIComponent(taskId)}/audio?rel_path=${encodeURIComponent(nextIt.rel_path)}&wf=1`;
      try {
        const entry = await decodeWaveformEntry(waveUrl, controller.signal, cacheKey);
        if (!entry || runId !== state.waveformPrefetchRunId || state.activeTaskId !== taskId) return;
        cacheWaveformEntry(cacheKey, entry);
      } catch (err) {
        if (err && err.name === "AbortError") return;
      }
    }
  }

  async function loadWaveformForClip(taskId, relPath, audioUrl, queueIdx = -1, deferMs = 0) {
    const cacheKey = `${taskId}::${relPath}`;
    if (state.waveformDeferTimer) {
      clearTimeout(state.waveformDeferTimer);
      state.waveformDeferTimer = null;
    }
    if (state.waveformAbort) {
      state.waveformAbort.abort();
      state.waveformAbort = null;
    }

    if (state.waveformCache.has(cacheKey)) {
      state.currentWaveform = state.waveformCache.get(cacheKey);
      $("waveformLoading").classList.add("hidden");
      drawWaveform();
      if (queueIdx >= 0 && state.waveformPrefetchCount > 0) {
        schedulePrefetchUpcoming(taskId, queueIdx, state.waveformPrefetchCount, 45);
      }
      return;
    }

    // Prioritize current clip <audio> playback over background prefetches & waveform fetch
    cancelWaveformPrefetch();

    state.currentWaveform = null;
    drawWaveform();
    $("waveformLoading").classList.remove("hidden");

    const controller = new AbortController();
    state.waveformAbort = controller;

    // Give <audio> first shot at HTTP/disk on cache miss, and use distinct &wf=1 URL so Chrome never locks the same cache entry
    if (deferMs > 0) {
      await new Promise((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          clipAudio.removeEventListener("canplay", done);
          clipAudio.removeEventListener("playing", done);
          controller.signal.removeEventListener("abort", done);
          if (state.waveformDeferTimer) {
            clearTimeout(state.waveformDeferTimer);
            state.waveformDeferTimer = null;
          }
          resolve();
        };
        clipAudio.addEventListener("canplay", done, { once: true });
        clipAudio.addEventListener("playing", done, { once: true });
        controller.signal.addEventListener("abort", done, { once: true });
        state.waveformDeferTimer = setTimeout(done, deferMs);
      });
      if (controller.signal.aborted) return;
    }

    const waveUrl = audioUrl.includes("?") ? `${audioUrl}&wf=1` : `${audioUrl}?wf=1`;

    try {
      const entry = await decodeWaveformEntry(waveUrl, controller.signal, cacheKey);
      if (!entry || controller.signal.aborted) {
        if (!controller.signal.aborted) $("waveformLoading").classList.add("hidden");
        return;
      }

      cacheWaveformEntry(cacheKey, entry);

      // Only apply if still on the same clip
      const curItem = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
      if (curItem && curItem.rel_path === relPath && state.activeTaskId === taskId) {
        state.currentWaveform = entry;
        $("waveformLoading").classList.add("hidden");
        drawWaveform();
        if (queueIdx >= 0 && state.waveformPrefetchCount > 0) {
          schedulePrefetchUpcoming(taskId, queueIdx, state.waveformPrefetchCount, 45);
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      $("waveformLoading").classList.add("hidden");
    }
  }

  function seekFromPointerEvent(e, shouldPlay = false) {
    const rect = waveformStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const item = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
    const dur =
      Number.isFinite(clipAudio.duration) && clipAudio.duration > 0
        ? clipAudio.duration
        : item
        ? Number(item.duration_sec || 0)
        : 0;
    if (dur > 0 && clipAudio.src) {
      clipAudio.currentTime = ratio * dur;
      updateDawTimeDisplay();
      drawWaveform();
      if (shouldPlay) {
        stopAnchorAudio();
        clipAudio.play().catch(() => {});
      }
    }
  }

  waveformStage.addEventListener("pointerdown", (e) => {
    state.isDraggingWave = true;
    waveformStage.setPointerCapture(e.pointerId);
    seekFromPointerEvent(e, true);
  });

  waveformStage.addEventListener("pointermove", (e) => {
    const rect = waveformStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    state.hoverRatio = ratio;
    const relY = e.clientY - rect.top;
    state.hoverY = relY;

    const item = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
    const dur =
      Number.isFinite(clipAudio.duration) && clipAudio.duration > 0
        ? clipAudio.duration
        : item
        ? Number(item.duration_sec || 0)
        : 0;

    if (dur > 0) {
      let tipTxt = fmtClock(ratio * dur);
      const wf = state.currentWaveform;
      const viewMode = state.waveViewMode || "dual";
      if (wf && wf.spec && (viewMode === "dual" || viewMode === "spec")) {
        const rulerH = 16;
        const specTop = viewMode === "dual" ? rulerH + Math.round((rect.height - rulerH) * 0.34) + 1 : rulerH;
        const specH = rect.height - specTop;
        if (relY >= specTop && specH > 10) {
          const fy = 1 - Math.max(0, Math.min(1, (relY - specTop) / specH));
          const hz = wf.spec.fMin * Math.pow(wf.spec.fMax / wf.spec.fMin, fy);
          const hzStr = hz >= 1000 ? `${(hz / 1000).toFixed(2)}kHz` : `${Math.round(hz)}Hz`;
          tipTxt += ` · ${hzStr}`;
        }
      }
      waveformHoverTip.textContent = tipTxt;
      waveformHoverTip.style.left = `${Math.max(54, Math.min(rect.width - 54, ratio * rect.width))}px`;
      waveformHoverTip.classList.remove("hidden");
    }

    if (state.isDraggingWave) {
      seekFromPointerEvent(e, false);
    } else {
      drawWaveform();
    }
  });

  waveformStage.addEventListener("pointerup", (e) => {
    if (state.isDraggingWave) {
      state.isDraggingWave = false;
      try {
        waveformStage.releasePointerCapture(e.pointerId);
      } catch (_) {}
    }
  });

  waveformStage.addEventListener("pointerleave", () => {
    state.hoverRatio = null;
    waveformHoverTip.classList.add("hidden");
    drawWaveform();
  });

  window.addEventListener("resize", () => {
    if (state.activeTab === "review") drawWaveform();
  });

  // -------------------- Audio Mutex Control --------------------

  function stopAnchorAudio() {
    if (!anchorAudio.paused) {
      anchorAudio.pause();
    }
    updateAnchorBadge();
  }

  function stopClipAudio() {
    if (!clipAudio.paused) {
      clipAudio.pause();
    }
    stopWaveformRaf();
    updatePlayerStateBadge();
  }

  clipAudio.addEventListener("play", () => {
    stopAnchorAudio();
    applyAudioSettings();
    updatePlayerStateBadge();
    startWaveformRaf();
  });
  clipAudio.addEventListener("pause", () => {
    stopWaveformRaf();
    updatePlayerStateBadge();
    drawWaveform();
  });
  clipAudio.addEventListener("ended", () => {
    stopWaveformRaf();
    updatePlayerStateBadge();
    updateDawTimeDisplay();
    drawWaveform();
  });
  clipAudio.addEventListener("loadedmetadata", () => {
    applyAudioSettings();
    updateDawTimeDisplay();
    drawWaveform();
  });

  anchorAudio.addEventListener("play", () => {
    stopClipAudio();
    applyAudioSettings();
    updateAnchorBadge();
    dismissDriftAlert();
  });
  anchorAudio.addEventListener("pause", updateAnchorBadge);
  anchorAudio.addEventListener("ended", updateAnchorBadge);

  function updatePlayerStateBadge() {
    const badge = $("playerStateBadge");
    const playBtn = $("btnPlayPause");
    if (!badge) return;
    if (!anchorAudio.paused) {
      badge.className = "badge badge-warn";
      badge.textContent = `参考音 #${state.activeAnchorIdx + 1} 对比中`;
      if (playBtn) playBtn.innerHTML = `<kbd>Space</kbd><svg class="ico ico-xs"><use href="#ico-play"/></svg><span>播切片</span>`;
    } else if (!clipAudio.paused && clipAudio.src) {
      badge.className = "badge badge-good";
      badge.textContent = "播放中";
      if (playBtn) playBtn.innerHTML = `<kbd>Space</kbd><svg class="ico ico-xs"><use href="#ico-pause"/></svg><span>暂停</span>`;
    } else {
      badge.className = "badge badge-muted";
      badge.textContent = "已暂停";
      if (playBtn) playBtn.innerHTML = `<kbd>Space</kbd><svg class="ico ico-xs"><use href="#ico-play"/></svg><span>播放</span>`;
    }
  }

  function updateAnchorBadge() {
    const badge = $("anchorPlayBadge");
    const focusBadge = $("focusAnchorStatus");
    let cls = "badge badge-muted";
    let text = "未设参考音";
    if (state.anchors.length) {
      if (!anchorAudio.paused) {
        cls = "badge badge-warn";
        text = `播参考 #${state.activeAnchorIdx + 1}`;
      } else {
        cls = "badge badge-info";
        text = `参考音 (${state.anchors.length})`;
      }
    }
    if (badge) {
      badge.className = cls;
      badge.textContent = text;
    }
    if (focusBadge) {
      focusBadge.className = cls;
      focusBadge.textContent = text;
    }
    updatePlayerStateBadge();
  }

  function playAnchor(idx = null, toggleIfSame = false) {
    if (!state.activeTaskId || !state.anchors.length) {
      toast("请先设置至少 1 条标准参考音（听到最满意的切片时点「当前条设为参考音 1」，或在上方选 WAV）", "warn");
      return;
    }

    if (toggleIfSame && !anchorAudio.paused) {
      anchorAudio.pause();
      return;
    }

    let targetIdx;
    if (idx !== null) {
      if (idx >= state.anchors.length) {
        toast(`还没设置标准参考音 #${idx + 1}`, "warn");
        return;
      }
      targetIdx = idx;
    } else {
      targetIdx = state.activeAnchorIdx % state.anchors.length;
    }

    state.activeAnchorIdx = targetIdx;
    stopClipAudio();
    const url = `/api/tasks/${encodeURIComponent(state.activeTaskId)}/anchor_audio?index=${targetIdx}&t=${Date.now()}`;
    anchorAudio.src = url;
    anchorAudio.currentTime = 0;
    anchorAudio.play().catch((err) => {
      toast(`参考音播放失败: ${err.message}`, "error");
    });
    updateAnchorBadge();
  }

  function handleSpaceAnchorToggle() {
    if (!state.anchors.length) {
      toast("请先设置至少 1 条标准参考音（点击「当前条设为参考音 1」或上方选 WAV）", "warn");
      return;
    }
    if (!anchorAudio.paused) {
      anchorAudio.pause();
      if (state.anchors.length > 1) {
        state.activeAnchorIdx = (state.activeAnchorIdx + 1) % state.anchors.length;
      }
      updateAnchorBadge();
      return;
    }
    playAnchor(null, false);
  }

  // ==================== Focus Review Mode ====================

  function setFocusMode(enabled) {
    state.focusMode = Boolean(enabled) && state.activeTab === "review";
    document.body.classList.toggle("focus-mode", state.focusMode);
    const btn = $("btnFocusMode");
    if (btn) btn.classList.toggle("is-active", state.focusMode);
    if (state.taskData) {
      $("focusTaskName").textContent = state.taskData.name || state.taskData.task_id;
    }
    requestAnimationFrame(() => drawWaveform());
  }

  function toggleFocusMode() {
    if (state.activeTab !== "review") return;
    setFocusMode(!state.focusMode);
  }

  // ==================== Header & Persistent Stats ====================

  function renderHeaderStats(stats) {
    if (!stats) return;
    const hb = stats.human_buckets || {};
    const fc = stats.forecast || {};
    const fcMain = fc.main || { reviewed_count: 0, min_samples: 20, ready: false, approved_sec: 0, unreviewed_sec: 0, pass_rate: 0, predicted_sec: 0 };
    const fcHigh = fc.high || { reviewed_count: 0, min_samples: 20, ready: false, approved_sec: 0, unreviewed_sec: 0, pass_rate: 0, predicted_sec: 0 };
    const minN = fc.min_samples || 20;

    const appMin = (fc.total_approved_sec || 0) / 60.0;
    const predMin = (fc.total_predicted_sec || 0) / 60.0;
    const bMin = (fc.b_standby_sec || 0) / 60.0;
    const combRatePct = ((fc.combined_pass_rate || 0) * 100).toFixed(0);

    const hdrMainEl = $("hdrForecastMain");
    const hdrSubEl = $("hdrForecastSub");
    const hdrBox = $("hdrForecastBox");

    if (!fc.any_ready) {
      const mainRev = fcMain.reviewed_count || 0;
      const highRev = fcHigh.reviewed_count || 0;
      const showRev = mainRev >= highRev ? mainRev : highRev;
      hdrMainEl.textContent = `积累 ${showRev}/${minN}`;
      hdrMainEl.classList.add("fm-cold");
      hdrSubEl.textContent = `已过 ${appMin.toFixed(1)}m`;
      $("focusAMainText").textContent = `样本积累中 (${showRev}/${minN}) · 已过 ${appMin.toFixed(2)}m · B备选 ${bMin.toFixed(2)}m`;
    } else {
      hdrMainEl.textContent = `${predMin.toFixed(1)}m (${combRatePct}%)`;
      hdrMainEl.classList.remove("fm-cold");
      const mPart = fcMain.ready
        ? `主 ${((fcMain.predicted_sec || 0) / 60).toFixed(1)}m(${((fcMain.pass_rate || 0) * 100).toFixed(0)}%)`
        : `主 样本${fcMain.reviewed_count}/${minN}`;
      const hPart = fcHigh.ready
        ? `高 ${((fcHigh.predicted_sec || 0) / 60).toFixed(1)}m(${((fcHigh.pass_rate || 0) * 100).toFixed(0)}%)`
        : `高 样本${fcHigh.reviewed_count}/${minN}`;
      hdrSubEl.textContent = `已过 ${appMin.toFixed(1)}m · B ${bMin.toFixed(1)}m`;
      $("focusAMainText").textContent = `预计可用 ${predMin.toFixed(1)}m (${combRatePct}%) · ${mPart} · ${hPart} · B备选 ${bMin.toFixed(1)}m`;
    }

    if (hdrBox) {
      hdrBox.title =
        `实时预测可用时长（每池满 ${minN} 条启用动态预测）\n` +
        `• 主力池 (auto_main): 已审 ${fcMain.reviewed_count}/${minN}，通过率 ${(fcMain.pass_rate * 100).toFixed(1)}%，已过 ${(fcMain.approved_sec / 60).toFixed(2)}m，预计 ${(fcMain.predicted_sec / 60).toFixed(2)}m\n` +
        `• 高音池 (auto_watch_high): 已审 ${fcHigh.reviewed_count}/${minN}，通过率 ${(fcHigh.pass_rate * 100).toFixed(1)}%，已过 ${(fcHigh.approved_sec / 60).toFixed(2)}m，预计 ${(fcHigh.predicted_sec / 60).toFixed(2)}m\n` +
        `• B_备选 独立累计: ${fc.b_standby_count || 0} 条 (${bMin.toFixed(2)}m)`;
    }

    $("hdrMiniStats").innerHTML = `
      <span class="mini-pill pill-a" title="A_主力（按 1）：默认直接收纳进训练集 train_wavs/">A <strong>${hb["A_主力"]?.count || 0}</strong></span>
      <span class="mini-pill pill-b" title="B_备选（按 2）：备用池，默认不导出，A 不够时可在导出页合并收纳">B <strong>${hb["B_备选"]?.count || 0}</strong></span>
      <span class="mini-pill pill-c" title="C_干净高音（按 3）：默认全量收纳进训练集（可在导出页按需开启上限）">C <strong>${hb["C_干净高音"]?.count || 0}</strong></span>
      <span class="mini-pill pill-d" title="Trash_淘汰（按 4 或 D）：不收纳导出（不删原 WAV 文件）">淘 <strong>${hb["Trash_淘汰"]?.count || 0}</strong></span>
    `;
  }

  // ==================== Task Management ====================

  async function refreshTasks(selectTaskId = null) {
    const res = await api("/api/tasks");
    state.tasks = res.tasks || [];

    const sel = $("taskSelect");
    sel.innerHTML = state.tasks
      .map(
        (t) =>
          `<option value="${escapeHtml(t.task_id)}" title="${escapeHtml(t.name)} (${escapeHtml(t.task_id)})">${escapeHtml(t.name)} · ${t.total_count}条</option>`
      )
      .join("");

    if (!state.tasks.length) {
      stopAllTaskJobs();
      stopClipAudio();
      stopAnchorAudio();
      cancelWaveformPrefetch();
      clearAudioBlobCache();
      state.activeTaskId = "";
      state.taskData = null;
      state.stats = null;
      setFocusMode(false);
      $("btnDeleteTask").disabled = true;
      if (state.activeTab === "stems") {
        $("emptyState").classList.add("hidden");
        $("workspace").classList.remove("hidden");
      } else {
        $("workspace").classList.add("hidden");
        $("emptyState").classList.remove("hidden");
      }
      return;
    }

    $("emptyState").classList.add("hidden");
    $("workspace").classList.remove("hidden");
    $("btnDeleteTask").disabled = false;

    const targetId =
      selectTaskId && state.tasks.some((t) => t.task_id === selectTaskId)
        ? selectTaskId
        : state.tasks.some((t) => t.task_id === state.activeTaskId)
        ? state.activeTaskId
        : state.tasks[0].task_id;

    sel.value = targetId;
    await loadTask(targetId);
  }

  function stopAllTaskJobs() {
    stopScanPolling();
    stopAiBatchPolling();
    stopExtScorePolling();
    stopExportPolling();
    if (state.exportPreviewTimer) {
      clearTimeout(state.exportPreviewTimer);
      state.exportPreviewTimer = null;
    }
  }

  async function loadTask(taskId) {
    const seq = ++state.taskLoadSeq;
    stopAllTaskJobs();
    stopClipAudio();
    stopAnchorAudio();
    cancelWaveformPrefetch();
    clearAudioBlobCache();

    state.activeTaskId = taskId;
    localStorage.setItem("audio_studio_last_task", taskId);

    const data = await api(`/api/tasks/${encodeURIComponent(taskId)}`);
    if (seq !== state.taskLoadSeq || state.activeTaskId !== taskId) return;
    state.taskData = data.task;
    state.stats = data.stats;
    state.anchors = data.task.anchors || [];
    state.activeAnchorIdx = 0;
    state.undoStack = Array.isArray(data.task.undo_stack) ? data.task.undo_stack : [];
    state.sessionReviewedCount = 0;
    state.driftAlertShownFor = 0;
    dismissDriftAlert();
    updateSessionBadge();

    $("focusTaskName").textContent = data.task.name || data.task.task_id;
    $("dashSourceDir").textContent = data.task.source_dir || "";
    $("dashSourceDir").title = data.task.source_dir ? `${data.task.source_dir}（点击复制路径）` : "";
    $("dashCsvInput").value = data.task.external_csv || "";
    populateThresholds(data.task.thresholds || DEFAULT_THRESHOLDS);

    $("anchorInput0").value = state.anchors[0] || "";
    $("anchorInput1").value = state.anchors[1] || "";
    updateAnchorBadge();

    const cur = data.task.review_cursor || {};
    if (cur.filter_mode) $("revFilterSelect").value = cur.filter_mode;
    if (cur.sort_mode) $("revSortSelect").value = cur.sort_mode;
    $("revSearchInput").value = cur.search || "";

    renderDashboard(state.stats);
    renderHeaderStats(state.stats);

    if (data.scan && data.scan.running) {
      renderScanStatus(data.scan);
      startScanPolling();
    } else {
      $("scanProgressWrap").classList.add("hidden");
    }

    if (data.ai_batch && data.ai_batch.running) {
      renderAiBatchStatus(data.ai_batch);
      startAiBatchPolling();
    } else {
      renderAiBatchStatus(data.ai_batch || null);
    }

    if (data.ext_score_job && data.ext_score_job.running) {
      renderExtScoreStatus(data.ext_score_job);
      startExtScorePolling();
    } else {
      renderExtScoreStatus(data.ext_score_job || null);
    }

    await loadReviewQueue(cur.selected_group || "", cur.current_rel_path || "", false);

    if (state.activeTab === "export") {
      await refreshExportPreview();
      await refreshExportHistory();
    }
  }

  function syncHighF0ModeUI() {
    const mode = $("thHighF0Mode").value;
    $("thOffsetWrap").classList.toggle("hidden", mode !== "auto_semitone");
    $("thManualHzWrap").classList.toggle("hidden", mode !== "manual_hz");
  }

  function syncHfPresetFromInput(selectId, inputId) {
    const sel = $(selectId);
    const inp = $(inputId);
    if (!sel || !inp) return;
    const val = Math.round(Number(inp.value) || 0);
    const matched = Array.from(sel.options).some((opt) => opt.value !== "custom" && Number(opt.value) === val);
    sel.value = matched ? String(val) : "custom";
  }

  function syncHfTriageUI() {
    const on = Boolean($("thEnableHfTriage") && $("thEnableHfTriage").checked);
    if ($("thMinHf")) $("thMinHf").disabled = !on;
    if ($("thMaxHf")) $("thMaxHf").disabled = !on;
    if ($("thMinHfPreset")) $("thMinHfPreset").disabled = !on;
    if ($("thMaxHfPreset")) $("thMaxHfPreset").disabled = !on;
    syncHfPresetFromInput("thMinHfPreset", "thMinHf");
    syncHfPresetFromInput("thMaxHfPreset", "thMaxHf");
  }

  function populateThresholds(th) {
    $("thMinDur").value = th.min_duration_sec ?? 1.0;
    $("thMaxDur").value = th.max_duration_sec ?? 12.0;
    $("thClipRun").value = th.max_clip_run_limit ?? 3;
    $("thActiveRatio").value = th.min_active_vocal_ratio ?? 0.6;
    $("thEnableHfTriage").checked = th.enable_hf_triage !== false;
    $("thMinHf").value = th.min_hf_cutoff_hz ?? 11500;
    $("thMaxHf").value = th.max_hf_cutoff_hz ?? 0;
    $("thMaxPc").value = th.max_pc ?? 2.6;
    $("thHighF0Mode").value = th.high_f0_mode === "manual_hz" ? "manual_hz" : "auto_semitone";
    $("thHighF0Offset").value = th.high_f0_semitone_offset ?? 4.0;
    $("thHighF0").value = th.high_f0_hz ?? 370;
    $("thEnableReverbTriage").checked = Boolean(th.enable_reverb_triage);
    $("thMaxReverbScore").value = th.max_reverb_risk_score ?? 60;
    $("thEnableExtTriage").checked = Boolean(th.enable_ext_score_triage);
    $("thMinExtC50").value = th.min_ext_c50_db ?? 10;
    $("thMaxExtBad").value = th.max_ext_bad_score ?? 0.65;
    syncHighF0ModeUI();
    syncHfTriageUI();
  }

  function readThresholdInputs() {
    return {
      min_duration_sec: Number($("thMinDur").value),
      max_duration_sec: Number($("thMaxDur").value),
      max_clip_run_limit: Number($("thClipRun").value),
      min_active_vocal_ratio: Number($("thActiveRatio").value),
      enable_hf_triage: $("thEnableHfTriage").checked,
      min_hf_cutoff_hz: Number($("thMinHf").value) || 0,
      max_hf_cutoff_hz: Number($("thMaxHf").value) || 0,
      max_pc: Number($("thMaxPc").value),
      high_f0_mode: $("thHighF0Mode").value,
      high_f0_semitone_offset: Number($("thHighF0Offset").value),
      high_f0_hz: Number($("thHighF0").value),
      enable_reverb_triage: $("thEnableReverbTriage").checked,
      max_reverb_risk_score: Number($("thMaxReverbScore").value),
      enable_ext_score_triage: $("thEnableExtTriage").checked,
      min_ext_c50_db: Number($("thMinExtC50").value),
      max_ext_bad_score: Number($("thMaxExtBad").value),
    };
  }

  // ==================== Dashboard & Scanner ====================

  function renderSongGroupTable() {
    const groups = (state.stats && state.stats.song_groups) || [];
    const blTotal = groups.filter((g) => g.is_blacklisted).length;
    const aiTrashTotal = groups.filter((g) => (g.ai_trash || 0) > 0).length;
    const revHighTotal = groups.filter((g) => g.reverb_tier === "high" || g.reverb_tier === "warn").length;
    $("pillBlacklistedCount").textContent = String(blTotal);
    $("pillAiTrashCount").textContent = String(aiTrashTotal);
    if ($("pillReverbHighCount")) $("pillReverbHighCount").textContent = String(revHighTotal);
    const blSummary = $("groupBlacklistSummary");
    if (blTotal > 0) {
      blSummary.textContent = `已拉黑 ${blTotal} 首`;
      blSummary.classList.remove("hidden");
    } else {
      blSummary.classList.add("hidden");
    }

    const q = state.groupSearchText.trim().toLowerCase();
    let filtered = groups.filter((g) => {
      if (q && !(g.song_group || "").toLowerCase().includes(q)) return false;
      if (state.groupFilterMode === "unreviewed" && g.reviewed >= g.count) return false;
      if (state.groupFilterMode === "has_high" && (g.auto_watch_high || 0) <= 0) return false;
      if (state.groupFilterMode === "reverb_high" && g.reverb_tier !== "high" && g.reverb_tier !== "warn") return false;
      if (state.groupFilterMode === "ai_trash" && (g.ai_trash || 0) <= 0) return false;
      if (state.groupFilterMode === "blacklisted" && !g.is_blacklisted) return false;
      if (state.groupFilterMode === "has_trash" && (g["Trash_淘汰"] || 0) <= 0) return false;
      return true;
    });
    if (state.groupFilterMode === "reverb_high") {
      filtered = [...filtered].sort((a, b) => Number(b.reverb_median_score || 0) - Number(a.reverb_median_score || 0));
    }

    $("groupCountBadge").textContent =
      filtered.length === groups.length ? `${groups.length} 组` : `${filtered.length} / ${groups.length} 组`;

    const tbody = $("groupTableBody");
    if (!groups.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">请先点击上方「增量扫描」加载音频切片</td></tr>`;
    } else if (!filtered.length) {
      const emptyTxt =
        state.groupFilterMode === "blacklisted"
          ? "当前没有被整组拉黑的歌曲"
          : state.groupFilterMode === "reverb_high"
          ? "当前没有检测到高危混响歌（若尚未扫过，请点上方「极速补扫混响」）"
          : "没有匹配的歌曲分组";
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">${emptyTxt}</td></tr>`;
    } else {
      const fmtNum = (val, cls) =>
        val > 0 ? `<span class="${cls}">${val}</span>` : `<span class="num-zero">0</span>`;
      tbody.innerHTML = filtered
        .map((g, idx) => {
          const rowCls = g.is_blacklisted ? "row-blacklisted" : "";
          const blBadge = g.is_blacklisted
            ? `<span class="badge badge-danger">已拉黑</span>`
            : g.partial_trashed
            ? `<span class="badge badge-warn">含 ${g["Trash_淘汰"]} 淘</span>`
            : "";
          const revBadge =
            g.reverb_tier === "high"
              ? `<span class="badge badge-danger mono" title="纯 CPU 单声道混响中位分 ${g.reverb_median_score}（≥30 为整首高危混响，建议抽听后一键拉黑）">混响 ${Math.round(g.reverb_median_score)}</span>`
              : g.reverb_tier === "warn"
              ? `<span class="badge badge-warn mono" title="纯 CPU 单声道混响中位分 ${g.reverb_median_score}（偏湿，注意排查回音）">偏湿 ${Math.round(g.reverb_median_score)}</span>`
              : g.reverb_tier === "clean"
              ? `<span class="badge badge-good mono" title="纯 CPU 单声道混响中位分 ${g.reverb_median_score}（干声）">干 ${Math.round(g.reverb_median_score)}</span>`
              : "";
          const aiBadge =
            (g.ai_analyzed || 0) > 0
              ? `<span class="badge badge-info mono" title="AI已抽检 ${g.ai_analyzed} 条，其中建议淘汰 ${g.ai_trash || 0} 条">AI ${g.ai_analyzed}${g.ai_trash ? `/${g.ai_trash}淘` : ""}</span>`
              : "";
          const actionBtns = g.is_blacklisted
            ? `<button class="btn btn-secondary btn-xs btn-jump-group" data-group="${escapeHtml(g.song_group)}" data-blacklisted="1" type="button" title="去盲审台查看这首被拉黑歌曲的全部切片">复核</button>
               <button class="btn btn-good-ghost btn-xs btn-restore-group-row" data-group="${escapeHtml(g.song_group)}" type="button" title="取消拉黑：把这首歌的全部 Trash_淘汰 标记清空，恢复回未审队列（不删原文件）">恢复</button>`
            : `<button class="btn btn-secondary btn-xs btn-jump-group" data-group="${escapeHtml(g.song_group)}" type="button" title="跳转到盲审台并只看这首歌的切片">去审</button>
               <button class="btn btn-danger-ghost btn-xs btn-trash-group-row" data-group="${escapeHtml(g.song_group)}" type="button" title="一键把这首歌全部切片标为 Trash_淘汰（可在「已拉黑」列表随时恢复，绝不删原文件）">拉黑</button>` +
              (g.partial_trashed
                ? `<button class="btn btn-ghost btn-xs btn-restore-group-row" data-group="${escapeHtml(g.song_group)}" type="button" title="把这首歌内被淘汰的切片恢复为未审">清淘</button>`
                : "");
          return `
          <tr class="${rowCls}">
            <td class="mono td-row-idx">${idx + 1}</td>
            <td title="${escapeHtml(g.song_group)}"><div class="td-group-wrap"><strong>${escapeHtml(g.song_group)}</strong>${revBadge}${blBadge}${aiBadge}</div></td>
            <td class="mono td-nowrap">${g.count}条<span class="num-sep">·</span>${(g.duration_sec / 60).toFixed(1)}m</td>
            <td class="mono td-nowrap">${fmtNum(g.auto_main, "num-good")}<span class="num-sep">/</span>${fmtNum(g.auto_watch_high, "num-warn")}<span class="num-sep">/</span>${fmtNum(g.auto_trash, "num-danger")}</td>
            <td class="mono td-nowrap">${fmtNum(g["A_主力"], "num-good")}<span class="num-sep">/</span>${fmtNum(g["B_备选"], "num-info")}<span class="num-sep">/</span>${fmtNum(g["C_干净高音"], "num-warn")}<span class="num-sep">/</span>${fmtNum(g["Trash_淘汰"], "num-danger")}</td>
            <td><div class="table-action-row">${actionBtns}</div></td>
          </tr>
        `;
        })
        .join("");
    }
  }

  function renderDashboard(stats) {
    if (!stats) return;
    renderHeaderStats(stats);

    const ab = stats.auto_buckets || {};
    const hb = stats.human_buckets || {};

    $("kpiTotalCount").textContent = `${stats.total_count || 0} 条`;
    $("kpiTotalDur").textContent = fmtMin(stats.total_duration_sec || 0);

    $("kpiMainCount").textContent = `${ab.auto_main?.count || 0} 条`;
    $("kpiMainDur").textContent = `${fmtMin(ab.auto_main?.duration_sec || 0)} · 未审 ${stats.unreviewed_main_count || 0}`;

    $("kpiHighCount").textContent = `${ab.auto_watch_high?.count || 0} 条`;
    $("kpiHighDur").textContent = `${fmtMin(ab.auto_watch_high?.duration_sec || 0)} · 未审 ${stats.unreviewed_high_count || 0}`;

    $("kpiTrashCount").textContent = `${ab.auto_trash?.count || 0} 条`;
    $("kpiTrashDur").textContent = fmtMin(ab.auto_trash?.duration_sec || 0);

    // Stacked Overview Bars
    const totalMinStr = `${((stats.total_duration_sec || 0) / 60).toFixed(2)}m`;
    $("autoStackTotal").textContent = totalMinStr;
    $("humanStackTotal").textContent = totalMinStr;

    renderStackedBar($("autoStackTrack"), $("autoStackLegend"), [
      { label: "auto_main", value: ab.auto_main?.duration_sec || 0, cls: "seg-good", alwaysShow: true },
      { label: "auto_watch_high", value: ab.auto_watch_high?.duration_sec || 0, cls: "seg-warn", alwaysShow: true },
      { label: "auto_trash", value: ab.auto_trash?.duration_sec || 0, cls: "seg-danger", alwaysShow: true },
    ]);

    renderStackedBar($("humanStackTrack"), $("humanStackLegend"), [
      { label: "A_主力", value: hb["A_主力"]?.duration_sec || 0, cls: "seg-good", alwaysShow: true },
      { label: "B_备选", value: hb["B_备选"]?.duration_sec || 0, cls: "seg-info" },
      { label: "C_高音", value: hb["C_干净高音"]?.duration_sec || 0, cls: "seg-warn" },
      { label: "淘汰", value: hb["Trash_淘汰"]?.duration_sec || 0, cls: "seg-danger" },
      { label: "未审", value: hb["unreviewed"]?.duration_sec || 0, cls: "seg-muted", alwaysShow: true },
    ]);

    // Dashboard Real-Time Usable Duration Forecast Panel
    const fc = stats.forecast || {};
    const fcMain = fc.main || { reviewed_count: 0, min_samples: 20, ready: false, approved_sec: 0, unreviewed_sec: 0, pass_rate: 0, predicted_sec: 0 };
    const fcHigh = fc.high || { reviewed_count: 0, min_samples: 20, ready: false, approved_sec: 0, unreviewed_sec: 0, pass_rate: 0, predicted_sec: 0 };
    const minN = fc.min_samples || 20;
    const appMin = (fc.total_approved_sec || 0) / 60.0;
    const predMin = (fc.total_predicted_sec || 0) / 60.0;
    const bMin = (fc.b_standby_sec || 0) / 60.0;

    $("dashBStandbyVal").textContent = `${bMin.toFixed(2)}m (${fc.b_standby_count || 0}条)`;

    const fcBadge = $("dashForecastBadge");
    if (!fc.any_ready) {
      const showRev = Math.max(fcMain.reviewed_count || 0, fcHigh.reviewed_count || 0);
      fcBadge.className = "badge badge-warn";
      fcBadge.textContent = `样本积累中 (${showRev}/${minN})`;
      $("dashForecastBig").textContent = `样本积累中 (已审 ${showRev}/${minN})`;
      $("dashForecastBig").style.color = "var(--warn)";
      $("dashForecastSub").textContent = `当前已通过 ${appMin.toFixed(2)} 分钟，任一待审池审满 ${minN} 条后即实时预测最终可用时长。`;
    } else {
      const combPct = ((fc.combined_pass_rate || 0) * 100).toFixed(1);
      fcBadge.className = "badge badge-good";
      fcBadge.textContent = `综合通过率 ${combPct}%`;
      $("dashForecastBig").textContent = `预计可用 ${predMin.toFixed(2)} 分钟`;
      $("dashForecastBig").style.color = "var(--good)";
      $("dashForecastSub").textContent = `已通过 ${appMin.toFixed(2)} 分钟 · 分池动态估算（主力池 + 高音池汇总）`;
    }

    if (fcMain.ready) {
      $("fcMainRate").className = "badge badge-good";
      $("fcMainRate").textContent = `通过率 ${(fcMain.pass_rate * 100).toFixed(1)}%`;
      $("fcMainPred").textContent = `预计 ${(fcMain.predicted_sec / 60).toFixed(2)} 分钟`;
    } else {
      $("fcMainRate").className = "badge badge-muted";
      $("fcMainRate").textContent = `已审 ${fcMain.reviewed_count}/${minN}`;
      $("fcMainPred").textContent = `样本积累中 (${fcMain.reviewed_count}/${minN})`;
    }
    $("fcMainDetail").textContent = `已过 ${(fcMain.approved_sec / 60).toFixed(2)}m · 待审 ${(fcMain.unreviewed_sec / 60).toFixed(2)}m`;

    if (fcHigh.ready) {
      $("fcHighRate").className = "badge badge-warn";
      $("fcHighRate").textContent = `通过率 ${(fcHigh.pass_rate * 100).toFixed(1)}%`;
      $("fcHighPred").textContent = `预计 ${(fcHigh.predicted_sec / 60).toFixed(2)} 分钟`;
    } else {
      $("fcHighRate").className = "badge badge-muted";
      $("fcHighRate").textContent = `已审 ${fcHigh.reviewed_count}/${minN}`;
      $("fcHighPred").textContent = `样本积累中 (${fcHigh.reviewed_count}/${minN})`;
    }
    $("fcHighDetail").textContent = `已过 ${(fcHigh.approved_sec / 60).toFixed(2)}m · 待审 ${(fcHigh.unreviewed_sec / 60).toFixed(2)}m`;

    // Adaptive MIDI F0 profile readout
    const fp = stats.f0_profile || {};
    const effHz = Number(fp.effective_high_f0_hz || 370);
    const effNote = fp.effective_high_f0_note || "--";
    $("kpiMainF0Hint").textContent = `(≤${effHz.toFixed(0)}Hz ${effNote})`;
    $("kpiHighF0Hint").textContent = `(>${effHz.toFixed(0)}Hz ${effNote})`;
    if (fp.valid_f0_count > 0) {
      const modeDesc =
        fp.high_f0_mode === "manual_hz"
          ? `手动 ${effHz.toFixed(1)} Hz (${effNote})`
          : `自适应 M${fp.high_f0_semitone_offset >= 0 ? "+" : ""}${fp.high_f0_semitone_offset} 半音 = ${effHz.toFixed(1)} Hz (${effNote})`;
      $("f0ProfileBadge").textContent = `中位数 M: ${fp.median_hz}Hz (${fp.median_note}) · 分流 ${effHz.toFixed(0)}Hz (${effNote})`;
      $("thF0EffectiveHint").textContent =
        `当前生效高音分流线：${modeDesc} ｜ 数据集有效基频中位数 M = ${fp.median_hz} Hz (${fp.median_note}, MIDI ${fp.median_midi})，P25~P75 = ${fp.p25_hz}~${fp.p75_hz} Hz`;
    } else {
      $("f0ProfileBadge").textContent = `自适应 M + 4 半音隔离`;
      $("thF0EffectiveHint").textContent = `扫描音频后自动计算数据集 MIDI 半音中位数 M 并按 M + 偏移划分高音池。`;
    }
    const th = stats.thresholds || {};
    if ($("thSummaryPill")) {
      const revTag = th.enable_reverb_triage ? ` · 混响<${th.max_reverb_risk_score ?? 60}` : "";
      let hfTag = "高频不筛";
      if (th.enable_hf_triage !== false) {
        const minK = Math.round(((th.min_hf_cutoff_hz ?? 11500) / 1000) * 10) / 10;
        const maxK = Math.round(((th.max_hf_cutoff_hz ?? 0) / 1000) * 10) / 10;
        if (minK > 0 && maxK > 0) hfTag = `高频${minK}~${maxK}k`;
        else if (minK > 0) hfTag = `高频>${minK}k`;
        else if (maxK > 0) hfTag = `高频≤${maxK}k`;
      }
      $("thSummaryPill").textContent = `${th.min_duration_sec ?? 1.0}~${th.max_duration_sec ?? 12}s · ${hfTag} · 高音>${effHz.toFixed(0)}Hz${revTag}`;
    }

    // Fast reverb-only scan button hint + mono reverb distribution chart
    const revScanned = Number(stats.reverb_scanned_count || 0);
    const totCount = Number(stats.total_count || 0);
    const revHighGroups = Number(stats.reverb_high_groups_count || 0);
    if ($("btnScanReverbLabel")) {
      $("btnScanReverbLabel").textContent =
        totCount > 0 && revScanned < totCount
          ? `极速补扫混响 (缺 ${totCount - revScanned})`
          : "重扫混响指标";
    }
    if ($("reverbDistBadge")) {
      const rb = $("reverbDistBadge");
      if (revScanned <= 0) {
        rb.className = "badge badge-muted";
        rb.textContent = "待补扫";
      } else if (revHighGroups > 0) {
        rb.className = "badge badge-danger";
        rb.textContent = `已扫 ${revScanned} · 高危歌 ${revHighGroups} 首`;
      } else {
        rb.className = "badge badge-good";
        rb.textContent = `已扫 ${revScanned} 条 · 整体偏干`;
      }
    }
    const rDist = stats.reverb_distribution || {};
    if ($("reverbChart")) {
      if (revScanned <= 0) {
        $("reverbChart").innerHTML = `<div class="hint-text">点击上方「极速补扫混响」（跳过基频重算，约 20 秒完成）即可生成全集单声道混响分布与整首歌高危标红。</div>`;
      } else {
        renderBarChart(
          $("reverbChart"),
          [
            { k: "clean", fill: "fill-good" },
            { k: "slight", fill: "fill-info" },
            { k: "wet", fill: "fill-warn" },
            { k: "heavy", fill: "fill-danger" },
          ].map(({ k, fill }) => {
            const b = rDist[k] || { label: k, count: 0, duration_sec: 0 };
            return {
              label: b.label,
              value: b.count,
              fillClass: fill,
              text: `${b.count}条 (${(b.duration_sec / 60).toFixed(1)}m)`,
            };
          })
        );
      }
    }

    // Bandwidth distribution
    const bw = stats.bandwidth_distribution || {};
    renderBarChart(
      $("bwChart"),
      [
        { k: "le_11_5k", fill: "fill-danger" },
        { k: "11_5k_14k", fill: "fill-warn" },
        { k: "14k_16k", fill: "fill-info" },
        { k: "gt_16k", fill: "fill-good" },
      ].map(({ k, fill }) => {
        const b = bw[k] || { label: k, count: 0, duration_sec: 0 };
        return {
          label: b.label,
          value: b.count,
          fillClass: fill,
          text: `${b.count}条 (${(b.duration_sec / 60).toFixed(1)}m)`,
        };
      })
    );

    // Adaptive F0 distribution
    const f0 = stats.f0_distribution || {};
    renderBarChart(
      $("f0Chart"),
      [
        { k: "no_f0", fill: "fill-muted" },
        { k: "lt_m_minus_4", fill: "fill-info" },
        { k: "m_minus_4_to_m", fill: "fill-good" },
        { k: "m_to_m_plus_4", fill: "fill-good" },
        { k: "m_plus_4_to_m_plus_8", fill: "fill-warn" },
        { k: "gt_m_plus_8", fill: "fill-danger" },
      ].map(({ k, fill }) => {
        const b = f0[k] || { label: k, count: 0, duration_sec: 0 };
        return {
          label: b.label,
          value: b.count,
          fillClass: fill,
          text: `${b.count}条 (${(b.duration_sec / 60).toFixed(1)}m)`,
        };
      })
    );

    // Human label summary badge
    $("humanSummaryBadge").textContent = `已审 ${stats.reviewed_count || 0} / ${stats.total_count || 0}`;

    // Review group dropdown + filtered dashboard table
    const groups = stats.song_groups || [];
    const prevSelGroup = $("revGroupSelect").value;
    $("revGroupSelect").innerHTML =
      `<option value="">全部歌曲分组 (${groups.length})</option>` +
      groups
        .map((g) => {
          const blMark = g.is_blacklisted ? " [已拉黑]" : "";
          return `<option value="${escapeHtml(g.song_group)}">${escapeHtml(g.song_group)} (${g.count}条 / ${(g.duration_sec / 60).toFixed(1)}m)${blMark}</option>`;
        })
        .join("");
    if (groups.some((g) => g.song_group === prevSelGroup)) {
      $("revGroupSelect").value = prevSelGroup;
    }

    renderSongGroupTable();
  }

  function renderScanStatus(scan) {
    const wrap = $("scanProgressWrap");
    wrap.classList.remove("hidden");
    const pct = Number(scan.percent || 0).toFixed(1);
    $("scanProgressBar").style.width = `${pct}%`;
    if (scan.error) {
      $("scanStatusText").textContent = `扫描失败: ${scan.error}`;
      $("scanStatusDetail").textContent = `耗时 ${scan.elapsed_sec}s`;
    } else if (scan.running) {
      $("scanStatusText").textContent = `正在${scan.mode === "full" ? "全量重扫" : "增量扫描"}: ${scan.current_file || "..."}`;
      $("scanStatusDetail").textContent = `${scan.done} / ${scan.total} (${pct}%) · 耗时 ${scan.elapsed_sec}s`;
    } else {
      $("scanStatusText").textContent = `扫描完成（缓存跳过 ${scan.skipped_cached || 0} 条，异常 ${scan.failed || 0} 条）`;
      $("scanStatusDetail").textContent = `${scan.done} / ${scan.total} (100%) · 耗时 ${scan.elapsed_sec}s`;
    }
    $("btnScanIncremental").disabled = !!scan.running;
    $("btnScanFull").disabled = !!scan.running;
  }

  function stopScanPolling() {
    if (state.scanPollTimer) {
      clearTimeout(state.scanPollTimer);
      state.scanPollTimer = null;
    }
  }

  function startScanPolling() {
    stopScanPolling();
    const taskId = state.activeTaskId;
    if (!taskId) return;
    let errCount = 0;
    const poll = async () => {
      if (state.activeTaskId !== taskId) return;
      try {
        const res = await api(`/api/tasks/${encodeURIComponent(taskId)}/scan/status`);
        if (state.activeTaskId !== taskId) return;
        errCount = 0;
        renderScanStatus(res.scan);
        if (!res.scan.running) {
          stopScanPolling();
          if (res.stats) {
            state.stats = res.stats;
            renderDashboard(state.stats);
          }
          if (res.scan.error) {
            toast(`扫描出错: ${res.scan.error}`, "error");
          } else {
            toast("扫描完成，声学特征已持久化到 manifest.json", "good");
            await loadReviewQueue($("revGroupSelect").value, "", false);
          }
          return;
        }
      } catch (err) {
        errCount += 1;
        if (errCount >= 3) {
          stopScanPolling();
          toast(`查询扫描状态失败: ${err.message}`, "error");
          return;
        }
      }
      if (state.activeTaskId === taskId) {
        state.scanPollTimer = setTimeout(poll, 450);
      }
    };
    state.scanPollTimer = setTimeout(poll, 450);
  }

  async function triggerScan(mode) {
    if (!state.activeTaskId) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/scan`, {
        method: "POST",
        body: JSON.stringify({ mode }),
      });
      renderScanStatus(res.scan);
      startScanPolling();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ==================== Blind Review Studio ====================

  function updateSessionBadge() {
    const every = Number.isFinite(state.driftRemindEvery) ? state.driftRemindEvery : 25;
    if (every <= 0) {
      $("sessionCountBadge").textContent = `已审 ${state.sessionReviewedCount}`;
      $("focusSessionBadge").textContent = `已审 ${state.sessionReviewedCount}`;
      return;
    }
    const nextMark = Math.floor(state.sessionReviewedCount / every) * every + every;
    $("sessionCountBadge").textContent = `已审 ${state.sessionReviewedCount} / ${nextMark}`;
    $("focusSessionBadge").textContent = `已审 ${state.sessionReviewedCount} / ${nextMark}`;
  }

  function checkDriftAlert() {
    const every = Number.isFinite(state.driftRemindEvery) ? state.driftRemindEvery : 25;
    if (
      every > 0 &&
      state.sessionReviewedCount > 0 &&
      state.sessionReviewedCount % every === 0 &&
      state.driftAlertShownFor !== state.sessionReviewedCount
    ) {
      state.driftAlertShownFor = state.sessionReviewedCount;
      $("driftAlertMsg").textContent = `已连审 ${every} 条（本次共 ${state.sessionReviewedCount} 条），建议按 Q 听一下标准参考音洗洗耳朵，防止判断标准跑偏！`;
      $("driftAlert").classList.remove("hidden");
    }
  }

  function dismissDriftAlert() {
    $("driftAlert").classList.add("hidden");
  }

  async function loadReviewQueue(groupOverride = null, resumeRelPath = "", autoPlay = false) {
    if (!state.activeTaskId) return;
    if (groupOverride !== null) {
      $("revGroupSelect").value = groupOverride;
    }

    const reqTaskId = state.activeTaskId;
    const seq = ++state.queueLoadSeq;
    const filterMode = $("revFilterSelect").value;
    const sortMode = $("revSortSelect").value;
    const songGroup = $("revGroupSelect").value;
    const search = $("revSearchInput").value.trim();

    const params = new URLSearchParams({
      filter_mode: filterMode,
      sort_mode: sortMode,
      song_group: songGroup,
      search,
    });

    const res = await api(
      `/api/tasks/${encodeURIComponent(reqTaskId)}/items?${params.toString()}`
    );
    if (seq !== state.queueLoadSeq || state.activeTaskId !== reqTaskId) return;
    state.queue = res.items || [];
    $("queueTotalBadge").textContent = `${state.queue.length} 条`;

    if (!state.queue.length) {
      state.currentIndex = -1;
      state.currentWaveform = null;
      stopClipAudio();
      clipAudio.removeAttribute("src");
      drawWaveform();
      const grpInfo = ((state.stats && state.stats.song_groups) || []).find((g) => g.song_group === songGroup);
      if (songGroup && grpInfo && grpInfo.is_blacklisted) {
        $("revEmptyTitle").textContent = `歌曲分组「${songGroup}」已整组拉黑 (${grpInfo.count} 条均为 Trash_淘汰)`;
        $("revEmptyHint").textContent = `当前筛选为「未审队列」，所以看不到已拉黑的切片。你可以点下方按钮查看或取消拉黑：`;
        $("revEmptyActions").classList.remove("hidden");
      } else {
        $("revEmptyTitle").textContent = "当前筛选队列为空";
        $("revEmptyHint").textContent = "可切换上方的「队列」或「歌曲分组」，或回到「预排雷看板」先执行扫描。";
        $("revEmptyActions").classList.add("hidden");
      }
      $("revEmptyMsg").classList.remove("hidden");
      $("revStageContent").classList.add("hidden");
      renderQueueSidebar();
      return;
    }

    $("revEmptyMsg").classList.add("hidden");
    $("revStageContent").classList.remove("hidden");

    let idx = 0;
    if (resumeRelPath) {
      const found = state.queue.findIndex((it) => it.rel_path === resumeRelPath);
      if (found >= 0) idx = found;
    }

    renderQueueSidebar();
    selectQueueIndex(idx, autoPlay);
  }

  function renderQueueSidebar() {
    const list = $("queueList");
    if (!state.queue.length) {
      list.innerHTML = `<div class="hint-text" style="padding:12px;text-align:center">队列为空</div>`;
      return;
    }

    const sortMode = $("revSortSelect").value;
    const selectedGroup = $("revGroupSelect").value;
    const showGroupHeaders = sortMode === "song_group" && !selectedGroup;

    // Pre-count items per song_group in the current queue
    const groupCounts = {};
    if (showGroupHeaders) {
      for (const it of state.queue) {
        const g = it.song_group || "default";
        groupCounts[g] = (groupCounts[g] || 0) + 1;
      }
    }

    let lastGroup = null;
    const parts = [];
    for (let idx = 0; idx < state.queue.length; idx++) {
      const it = state.queue[idx];
      const g = it.song_group || "default";
      if (showGroupHeaders && g !== lastGroup) {
        lastGroup = g;
        parts.push(
          `<div class="queue-group-header" data-group="${escapeHtml(g)}" title="点击只看「${escapeHtml(g)}」这首歌的切片"><span class="h-with-ico"><svg class="ico ico-xs ico-cyan"><use href="#ico-music"/></svg>${escapeHtml(g)}</span><span class="qgh-count">${groupCounts[g]} 条</span></div>`
        );
      }
      const activeCls = idx === state.currentIndex ? "active" : "";
      const lblInfo = it.human_label ? LABEL_BADGE_MAP[it.human_label] : null;
      const badgeHtml = lblInfo
        ? `<span class="badge ${lblInfo.cls}">${lblInfo.text}</span>`
        : `<span class="badge badge-muted">未审</span>`;
      const aiHtml = formatAiMiniPill(it.ai_analysis);
      const revHtml = formatReverbMiniPill(it);
      parts.push(`
          <div class="queue-item ${activeCls}" data-qidx="${idx}" data-hlabel="${escapeHtml(it.human_label || "")}">
            <div class="qi-main">
              <div class="qi-name" title="${escapeHtml(it.rel_path)}">${escapeHtml(it.filename)}</div>
              <div class="qi-sub">${Number(it.duration_sec || 0).toFixed(1)}s · ${escapeHtml(it.f0_note || "--")} · ${(Number(it.hf_cutoff_hz || 0) / 1000).toFixed(1)}k</div>
            </div>
            <div style="display:flex;align-items:center">${revHtml}${aiHtml}${badgeHtml}</div>
          </div>
        `);
    }
    list.innerHTML = parts.join("");
  }

  function formatReverbMiniPill(it) {
    if (!it) return "";
    const sc = it.reverb_risk_score;
    if (sc !== null && sc !== undefined && Number(sc) >= 35) {
      const n = Math.round(Number(sc));
      const cls = n >= 50 ? "" : "rmp-warn";
      return `<span class="reverb-mini-pill ${cls}" title="纯 CPU 单声道混响/回音风险分 ${n}/100（动态 ${escapeHtml(it.inner_dyn_db ?? '--')}dB · 谷底 ${escapeHtml(it.valley_depth_db ?? '--')}dB）">混${n}</span>`;
    }
    return "";
  }

  function formatAiMiniPill(ai) {
    if (!ai || !ai.suggested_label) return "";
    const map = {
      "A_主力": { cls: "ai-mini-good", t: "AI·A" },
      "B_备选": { cls: "ai-mini-info", t: "AI·B" },
      "C_干净高音": { cls: "ai-mini-warn", t: "AI·C" },
      "Trash_淘汰": { cls: "ai-mini-danger", t: "AI·淘" },
    };
    const info = map[ai.suggested_label];
    if (!info) return "";
    return `<span class="ai-mini-pill ${info.cls}" title="Gemini建议: ${escapeHtml(ai.suggested_label)}｜${escapeHtml(ai.reason || "")}">${info.t}</span>`;
  }

  function updateQueueSidebarRow(idx) {
    const row = $("queueList").querySelector(`.queue-item[data-qidx="${idx}"]`);
    if (!row || !state.queue[idx]) return;
    const it = state.queue[idx];
    row.dataset.hlabel = it.human_label || "";
    const lblInfo = it.human_label ? LABEL_BADGE_MAP[it.human_label] : null;
    const rightWrap = row.lastElementChild;
    if (rightWrap) {
      rightWrap.innerHTML = `${formatReverbMiniPill(it)}${formatAiMiniPill(it.ai_analysis)}<span class="badge ${lblInfo ? lblInfo.cls : "badge-muted"}">${lblInfo ? lblInfo.text : "未审"}</span>`;
    }
  }

  function scheduleSaveCursor(relPath) {
    if (!state.activeTaskId) return;
    if (state.cursorSaveTimer) clearTimeout(state.cursorSaveTimer);
    state.cursorSaveTimer = setTimeout(() => {
      api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/cursor`, {
        method: "POST",
        body: JSON.stringify({
          filter_mode: $("revFilterSelect").value,
          sort_mode: $("revSortSelect").value,
          selected_group: $("revGroupSelect").value,
          search: $("revSearchInput").value.trim(),
          current_rel_path: relPath || "",
        }),
      }).catch(() => {});
    }, 300);
  }

  function selectQueueIndex(idx, shouldAutoPlay = true) {
    if (idx < 0 || idx >= state.queue.length) return;
    state.currentIndex = idx;
    const it = state.queue[idx];

    const prevActive = $("queueList").querySelector(".queue-item.active");
    if (prevActive) prevActive.classList.remove("active");
    const nextActive = $("queueList").querySelector(`.queue-item[data-qidx="${idx}"]`);
    if (nextActive) {
      nextActive.classList.add("active");
      nextActive.scrollIntoView({ block: "nearest" });
    }

    const curGroup = it.song_group || "default";
    let inGroupPos = 0;
    let inGroupTotal = 0;
    for (let i = 0; i < state.queue.length; i++) {
      if ((state.queue[i].song_group || "default") === curGroup) {
        inGroupTotal += 1;
        if (i <= idx) inGroupPos += 1;
      }
    }

    $("clipIndexBadge").textContent = `${idx + 1} / ${state.queue.length}`;
    $("clipFilename").textContent = it.filename;
    $("clipGroup").textContent = inGroupTotal > 0 ? `${curGroup} (本组第 ${inGroupPos} / ${inGroupTotal} 条)` : curGroup;
    $("clipRelPath").textContent = it.rel_path;

    const abInfo = AUTO_BADGE_MAP[it.auto_bucket] || { cls: "badge-muted", text: it.auto_bucket || "--" };
    $("clipAutoBadge").className = `badge ${abInfo.cls}`;
    $("clipAutoBadge").textContent = abInfo.text;

    const hlInfo = it.human_label ? LABEL_BADGE_MAP[it.human_label] : null;
    $("clipHumanBadge").className = `badge ${hlInfo ? hlInfo.cls : "badge-muted"}`;
    $("clipHumanBadge").textContent = hlInfo ? hlInfo.text : "未打标";

    document.querySelectorAll(".label-btn").forEach((btn) => {
      btn.classList.toggle("active-label", btn.dataset.label === it.human_label);
    });

    const reasonsBox = $("clipReasonsBox");
    if (it.auto_reasons && it.auto_reasons.length) {
      reasonsBox.classList.remove("hidden");
      reasonsBox.innerHTML = `<strong>机器隔离原因：</strong>${it.auto_reasons.map(escapeHtml).join("；")}`;
    } else {
      reasonsBox.classList.add("hidden");
      reasonsBox.textContent = "";
    }

    renderClipAiBox(it);

    const setTeleTone = (id, tone) => {
      const el = $(id);
      if (!el) return;
      el.classList.remove("tele-good", "tele-warn", "tele-danger");
      if (tone) el.classList.add(`tele-${tone}`);
    };
    const th = (state.stats && state.stats.thresholds) || DEFAULT_THRESHOLDS;

    const durVal = Number(it.duration_sec || 0);
    $("mDuration").textContent = fmtSec(durVal);
    $("mSilence").textContent = `首 ${(it.lead_silence_sec || 0).toFixed(2)}s / 尾 ${(it.trail_silence_sec || 0).toFixed(2)}s`;
    setTeleTone("teleCellDur", durVal < (th.min_duration_sec ?? 2) || durVal > (th.max_duration_sec ?? 12) ? "danger" : "");

    const f0Val = Number(it.median_f0_hz || 0);
    const effHighHz = Number(state.stats?.f0_profile?.effective_high_f0_hz || 370);
    $("mF0").textContent = f0Val > 0 ? `${f0Val.toFixed(1)} Hz` : "无有效 F0";
    $("mF0Note").textContent = f0Val > 0 ? `音名 ${it.f0_note || "--"}${f0Val > effHighHz ? " · 高音区" : ""}` : "--";
    setTeleTone("teleCellF0", f0Val <= 0 ? "danger" : f0Val > effHighHz ? "warn" : "");

    const hfVal = Number(it.hf_cutoff_hz || 0);
    $("mHf").textContent = `${(hfVal / 1000).toFixed(2)} kHz`;
    $("mHfTier").textContent = hfTierLabel(hfVal);
    setTeleTone("teleCellHf", hfVal <= (th.min_hf_cutoff_hz ?? 11500) ? "danger" : hfVal > 16000 ? "good" : "");

    const activeVal = Number(it.active_vocal_ratio || 0);
    $("mActive").textContent = `${(activeVal * 100).toFixed(1)}%`;
    $("mVoiced").textContent = `有声帧 ${((it.voiced_ratio || 0) * 100).toFixed(1)}%`;
    setTeleTone("teleCellActive", activeVal < (th.min_active_vocal_ratio ?? 0.6) ? "danger" : "");

    const clipRun = Number(it.max_clip_run || 0);
    $("mPeak").textContent = `${Number(it.peak_dbfs || -120).toFixed(1)} dBFS`;
    $("mClipRun").textContent = `连续削波 ${clipRun} 帧`;
    setTeleTone("teleCellPeak", clipRun >= (th.max_clip_run_limit ?? 3) ? "danger" : clipRun > 0 ? "warn" : "");

    const hasSm = it.side_mid_db !== null && it.side_mid_db !== undefined;
    const hasTd = it.tail_decay_db !== null && it.tail_decay_db !== undefined;
    const hasRev = it.reverb_risk_score !== null && it.reverb_risk_score !== undefined;
    const ext = it.ext_score && typeof it.ext_score === "object" ? it.ext_score : null;
    const smVal = hasSm ? Number(it.side_mid_db) : null;
    const tdVal = hasTd ? Number(it.tail_decay_db) : null;
    const revVal = hasRev ? Number(it.reverb_risk_score) : null;

    if (hasRev) {
      $("mSideMid").textContent = hasSm
        ? `${smVal.toFixed(1)}dB · ${Math.round(revVal)}分`
        : `混响 ${Math.round(revVal)} 分`;
      const extTag =
        ext && ext.c50_db !== undefined
          ? ` · C50 ${Number(ext.c50_db).toFixed(1)}`
          : ext && ext.bad_score !== undefined
          ? ` · 外${Math.round(Number(ext.bad_score) * 100)}%`
          : "";
      $("mTailDecay").textContent = `动${it.inner_dyn_db ?? "--"} · 谷${it.valley_depth_db ?? "--"}dB${extTag}`;
      const revCell = $("teleCellReverb");
      if (revCell) {
        const q30Pct = it.quiet30_ratio != null ? `${(Number(it.quiet30_ratio) * 100).toFixed(1)}%` : "--";
        revCell.title =
          `纯 CPU 单声道混响/回音雷达：综合风险 ${revVal.toFixed(1)}/100\n` +
          `• 句内动态范围: ${it.inner_dyn_db ?? "--"} dB（干声常 >36 dB）\n` +
          `• 深谷静音占比 (<-30dB): ${q30Pct}（重混响常 0~3%）\n` +
          `• 盲衰减斜率: ${it.decay_slope_db_s ?? "--"} dB/s（干声常 <-340）\n` +
          `• 音节间谷底: ${it.valley_depth_db ?? "--"} dB | SRMR: ${it.srmr_ratio ?? "--"} | 回声自相关: ${it.echo_peak ?? "--"}` +
          (ext ? `\n• 外部插件 (${ext.model || "external"}): ${JSON.stringify(ext)}` : "");
      }
    } else {
      $("mSideMid").textContent = hasSm ? `${smVal.toFixed(1)} dB` : "点看板补扫";
      $("mTailDecay").textContent = hasTd ? `尾音 ${tdVal.toFixed(1)} dB` : "单声道待补扫";
    }
    const revDanger =
      (hasRev && revVal >= 50.0) ||
      (hasSm && smVal >= -10.0) ||
      (hasTd && tdVal >= -14.0) ||
      Boolean(ext && ((ext.c50_db != null && Number(ext.c50_db) <= 10.0) || (ext.bad_score != null && Number(ext.bad_score) >= 0.65)));
    const revWarn =
      (hasRev && revVal >= 28.0) ||
      (hasSm && smVal >= -14.0) ||
      (hasTd && tdVal >= -19.0);
    const revGood = (hasRev && revVal < 15.0) || (hasSm && smVal <= -24.0);
    setTeleTone("teleCellReverb", revDanger ? "danger" : revWarn ? "warn" : revGood ? "good" : "");

    const hasPc = it.pc !== null && it.pc !== undefined;
    $("mPc").textContent = hasPc ? Number(it.pc).toFixed(2) : "—";
    $("mSr").textContent = `${it.sample_rate || 0} Hz · ${it.channels || 1}ch`;
    setTeleTone("teleCellPc", hasPc && Number(it.pc) >= (th.max_pc ?? 2.6) ? "danger" : "");

    stopAnchorAudio();
    state.clipPlaySeq += 1;
    const playSeq = state.clipPlaySeq;
    const cacheKey = `${state.activeTaskId}::${it.rel_path}`;
    const audioUrl = `/api/tasks/${encodeURIComponent(state.activeTaskId)}/audio?rel_path=${encodeURIComponent(it.rel_path)}`;
    const cachedBlobUrl = state.audioBlobCache.get(cacheKey) || "";
    if (cachedBlobUrl) {
      // Touch LRU order so actively played clip is never evicted first
      state.audioBlobCache.delete(cacheKey);
      state.audioBlobCache.set(cacheKey, cachedBlobUrl);
    }

    if (!clipAudio.paused) clipAudio.pause();
    clipAudio.src = cachedBlobUrl || audioUrl;
    applyAudioSettings();
    updateDawTimeDisplay();

    if (shouldAutoPlay && $("chkAutoPlay").checked) {
      const playPromise = clipAudio.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {
          // Ignore AbortError caused by rapid switching to a newer clip
          if (state.clipPlaySeq !== playSeq) return;
        });
      }
    }

    // Render waveform asynchronously (RAM hit is instant; miss defers slightly so <audio> wins HTTP/disk first)
    loadWaveformForClip(state.activeTaskId, it.rel_path, audioUrl, idx, cachedBlobUrl ? 0 : 75);

    scheduleSaveCursor(it.rel_path);
  }

  async function applyLabelToCurrent(newLabel, advance = true) {
    if (state.currentIndex < 0 || state.currentIndex >= state.queue.length) return;
    const idx = state.currentIndex;
    const item = state.queue[idx];
    const prevLabel = item.human_label ?? null;
    const nextRelPath =
      advance && idx + 1 < state.queue.length ? state.queue[idx + 1].rel_path : item.rel_path;

    state.undoStack.push({
      rel_path: item.rel_path,
      prev_label: prevLabel,
      new_label: newLabel,
    });
    if (state.undoStack.length > 200) state.undoStack.shift();

    item.human_label = newLabel;
    updateQueueSidebarRow(idx);
    if (newLabel !== null && prevLabel === null) {
      state.sessionReviewedCount += 1;
      updateSessionBadge();
      checkDriftAlert();
    }

    const reqTaskId = state.activeTaskId;
    const reqRelPath = item.rel_path;
    const didIncSession = newLabel !== null && prevLabel === null;
    state.labelPendingOps += 1;
    enqueueLabelOp(async () => {
      try {
        const res = await api(`/api/tasks/${encodeURIComponent(reqTaskId)}/label`, {
          method: "POST",
          body: JSON.stringify({
            rel_path: reqRelPath,
            human_label: newLabel,
            push_undo: true,
            next_rel_path: nextRelPath,
          }),
        });
        if (state.activeTaskId !== reqTaskId) return;
        if (Array.isArray(res.undo_stack) && state.labelPendingOps <= 1) {
          state.undoStack = res.undo_stack;
        }
        if (res.stats) {
          state.stats = res.stats;
          renderHeaderStats(state.stats);
        }
      } catch (err) {
        if (state.activeTaskId === reqTaskId) {
          const curIdx = state.queue.findIndex((x) => x.rel_path === reqRelPath);
          if (curIdx >= 0) {
            state.queue[curIdx].human_label = prevLabel;
            updateQueueSidebarRow(curIdx);
            if (state.currentIndex === curIdx) {
              selectQueueIndex(curIdx, false);
            }
          }
          if (didIncSession && state.sessionReviewedCount > 0) {
            state.sessionReviewedCount -= 1;
            updateSessionBadge();
          }
          if (state.undoStack.length && state.undoStack[state.undoStack.length - 1].rel_path === reqRelPath) {
            state.undoStack.pop();
          }
        }
        toast(`保存标签失败（已回滚）: ${err.message}`, "error");
      } finally {
        state.labelPendingOps = Math.max(0, state.labelPendingOps - 1);
      }
    });

    if (advance) {
      if (idx + 1 < state.queue.length) {
        selectQueueIndex(idx + 1, true);
      } else {
        selectQueueIndex(idx, false);
        stopClipAudio();
        toast("当前队列已全部审完！可切换其他待审池或进入「04 组装导出」。", "good", 4000);
      }
    } else {
      selectQueueIndex(idx, false);
    }
  }

  async function undoLastLabel() {
    if (!state.activeTaskId) return;
    if (!state.undoStack.length) {
      toast("没有可撤回的操作", "warn");
      return;
    }
    const reqTaskId = state.activeTaskId;
    await enqueueLabelOp(async () => {
      try {
        const res = await api(`/api/tasks/${encodeURIComponent(reqTaskId)}/undo`, {
          method: "POST",
        });
        if (state.activeTaskId !== reqTaskId) return;
        const op = res.undone;
        if (Array.isArray(res.undo_stack)) {
          state.undoStack = res.undo_stack;
        }
        if (res.stats) {
          state.stats = res.stats;
          renderHeaderStats(state.stats);
        }
        if (op && op.new_label !== null && op.prev_label === null && state.sessionReviewedCount > 0) {
          state.sessionReviewedCount -= 1;
          updateSessionBadge();
        }
        if (op && op.rel_path) {
          const qIdx = state.queue.findIndex((x) => x.rel_path === op.rel_path);
          if (qIdx >= 0) {
            state.queue[qIdx].human_label = op.prev_label;
            updateQueueSidebarRow(qIdx);
            selectQueueIndex(qIdx, true);
          } else {
            await loadReviewQueue(null, op.rel_path, true);
          }
          toast(`已撤回：${op.rel_path.split("/").pop()}`, "info", 1800);
        }
      } catch (err) {
        toast(`撤回失败: ${err.message}`, "error");
      }
    });
  }

  function replayCurrentClip() {
    if (state.currentIndex < 0 || !clipAudio.src) return;
    stopAnchorAudio();
    clipAudio.currentTime = 0;
    clipAudio.play().catch(() => {});
  }

  function toggleClipPlayPause() {
    if (state.currentIndex < 0 || !clipAudio.src) return;
    if (!clipAudio.paused) {
      clipAudio.pause();
    } else {
      stopAnchorAudio();
      clipAudio.play().catch(() => {});
    }
  }

  async function batchTrashSongGroup(groupName) {
    if (!state.activeTaskId || !groupName) {
      toast("请先选择具体的歌曲分组，或在盲审中打开对应歌曲的切片。", "warn");
      return;
    }
    const ok = await studioConfirm({
      title: `整组拉黑「${groupName}」`,
      message: `确认将该歌曲分组下的全部切片标为 Trash_淘汰 吗？`,
      sub: "仅更新 manifest.json 标签，绝不删除任何源 WAV 文件；随时可在「02 预排雷看板 → 已拉黑」一键恢复。",
      okText: "确认拉黑",
      danger: true,
    });
    if (!ok) return;

    // Remember the next song's first clip so Review Mode advances seamlessly instead of snapping to #0
    const wasInReview = state.activeTab === "review";
    const selGroupBefore = $("revGroupSelect").value;
    let nextResumeRel = "";
    let nextGroupOverride = selGroupBefore;
    if (wasInReview) {
      if (!selGroupBefore && state.queue.length) {
        const nextAfter = state.queue.slice(Math.max(0, state.currentIndex + 1)).find((x) => (x.song_group || "") !== groupName);
        if (nextAfter) nextResumeRel = nextAfter.rel_path;
      } else if (selGroupBefore === groupName) {
        const groups = (state.stats && state.stats.song_groups) || [];
        const curGIdx = groups.findIndex((g) => g.song_group === groupName);
        const nextGrp = groups.slice(curGIdx + 1).find((g) => !g.is_blacklisted) || groups.find((g) => g.song_group !== groupName && !g.is_blacklisted);
        nextGroupOverride = nextGrp ? nextGrp.song_group : "";
      }
    }

    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/batch_label`, {
        method: "POST",
        body: JSON.stringify({
          song_group: groupName,
          human_label: "Trash_淘汰",
          only_unreviewed: false,
        }),
      });
      state.stats = res.stats;
      renderDashboard(state.stats);
      toast(`已将分组「${groupName}」共 ${res.updated_count} 条标为 Trash_淘汰（可随时恢复）`, "good");
      await loadReviewQueue(nextGroupOverride, nextResumeRel, wasInReview && $("chkAutoPlay").checked);
    } catch (err) {
      toast(`整组标淘汰失败: ${err.message}`, "error");
    }
  }

  async function restoreSongGroupTrash(groupName) {
    if (!state.activeTaskId || !groupName) return;
    const ok = await studioConfirm({
      title: `恢复分组「${groupName}」`,
      message: `确认取消拉黑，将该分组下的 Trash_淘汰 切片全部恢复为「未审」状态吗？`,
      okText: "确认恢复",
      danger: false,
    });
    if (!ok) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/batch_label`, {
        method: "POST",
        body: JSON.stringify({
          song_group: groupName,
          human_label: null,
          only_label: "Trash_淘汰",
        }),
      });
      state.stats = res.stats;
      renderDashboard(state.stats);
      toast(`已恢复「${groupName}」共 ${res.updated_count} 条切片为未审状态`, "good");
      await loadReviewQueue($("revGroupSelect").value, "", false);
    } catch (err) {
      toast(`取消拉黑失败: ${err.message}`, "error");
    }
  }

  // ==================== Gemini Copilot & Config ====================

  function renderClipAiBox(item) {
    const box = $("clipAiBox");
    const ai = item && item.ai_analysis;
    if (!ai || !ai.suggested_label) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");

    const lblInfo = LABEL_BADGE_MAP[ai.suggested_label] || { cls: "badge-info", text: ai.suggested_label };
    $("clipAiLabelBadge").className = `badge ${lblInfo.cls}`;
    $("clipAiLabelBadge").textContent = `建议 ${lblInfo.text} (${ai.confidence || "med"})`;
    $("clipAiLabelBadge").title = "置信度档位：high(≥80%) 较稳妥 · medium(58%~79%) 建议复听 · low(<58%) 模型犹豫";

    const pills = [];
    const revMap = { none: ["无混响", "badge-good"], slight: ["微混可收", "badge-warn"], heavy: ["混响重", "badge-danger"] };
    const harmMap = { none: ["纯单人", "badge-good"], suspected: ["疑和声", "badge-warn"], obvious: ["有和声", "badge-danger"] };
    const tuneMap = { none: ["音色自然", "badge-good"], tight_vocal: ["闭合紧/太实", "badge-warn"], autotune_or_ele: ["疑修音电音", "badge-danger"] };
    if (revMap[ai.reverb_risk]) pills.push(`<span class="badge ${revMap[ai.reverb_risk][1]}">${revMap[ai.reverb_risk][0]}</span>`);
    if (harmMap[ai.harmony_risk]) pills.push(`<span class="badge ${harmMap[ai.harmony_risk][1]}">${harmMap[ai.harmony_risk][0]}</span>`);
    if (tuneMap[ai.tight_or_tune_risk]) pills.push(`<span class="badge ${tuneMap[ai.tight_or_tune_risk][1]}">${tuneMap[ai.tight_or_tune_risk][0]}</span>`);

    $("clipAiRiskPills").innerHTML = pills.join("");
    $("clipAiReasonText").textContent = ai.reason || "";

    const probBar = $("clipAiProbsBar");
    const dp = ai.decision_probs;
    if (dp && typeof dp === "object") {
      const chips = [];
      if (Number.isFinite(Number(dp.naturalness_0_3))) {
        const natPct = Math.max(0, Math.min(100, (Number(dp.naturalness_0_3) / 3.0) * 100));
        const cls = natPct >= 70 ? "pf-good" : natPct >= 45 ? "pf-warn" : "pf-danger";
        chips.push(
          `<span class="prob-meter-chip" title="自然度加权期望分（0~3）：2.4~3.0 理想自然本音 · 1.8~2.4 合格备选 · 1.0~1.8 偏紧偏实/小瑕 · 0~1.0 硬伤淘汰"><span>自然度 ${Number(dp.naturalness_0_3).toFixed(1)}/3</span><span class="prob-meter-track"><span class="prob-meter-fill ${cls}" style="width:${natPct.toFixed(0)}%"></span></span></span>`
        );
      }
      const bp = dp.bucket_probs || {};
      const bMap = [
        ["bucket_a", "A", "pf-good", "A_主力（核心自然本音）"],
        ["bucket_b", "B", "", "B_备选（次优备用）"],
        ["bucket_c", "C", "pf-warn", "C_干净高音（高音无电感）"],
        ["bucket_trash", "淘", "pf-danger", "Trash_淘汰（混响/和声/电音/太实）"],
      ];
      for (const [k, lbl, cls, desc] of bMap) {
        if (bp[k] !== undefined) {
          const pct = Math.max(0, Math.min(100, Number(bp[k]) * 100));
          if (pct >= 5) {
            chips.push(
              `<span class="prob-meter-chip" title="决策模型对「${desc}」的校准概率（四桶总和 100%）"><span>${lbl} ${pct.toFixed(0)}%</span><span class="prob-meter-track"><span class="prob-meter-fill ${cls}" style="width:${pct.toFixed(0)}%"></span></span></span>`
            );
          }
        }
      }
      if (dp.output_tokens !== undefined) {
        const inTok = Number(dp.input_tokens);
        const outTok = Number(dp.output_tokens);
        const inTokPart = Number.isFinite(inTok) && inTok > 0 ? `输入 ${inTok} · ` : "";
        const outTokTxt = Number.isFinite(outTok) ? String(outTok) : escapeHtml(dp.output_tokens);
        chips.push(`<span class="badge badge-muted mono" title="Gemini Decisions API 单次前向直接输出概率分布，零生成输出 Token（用于 50K TPM 实时精准计费校准）">${inTokPart}输出 ${outTokTxt} tok</span>`);
      }
      if (chips.length) {
        probBar.innerHTML = chips.join("");
        probBar.classList.remove("hidden");
      } else {
        probBar.classList.add("hidden");
      }
    } else {
      probBar.classList.add("hidden");
    }
  }

  async function adviseCurrentClipWithAi() {
    if (!state.activeTaskId || state.currentIndex < 0 || state.aiClipBusy) return;
    if (!state.aiConfig || !state.aiConfig.has_api_key) {
      toast("请先配置 Gemini API Key", "warn");
      openAiConfigModal();
      return;
    }
    const reqTaskId = state.activeTaskId;
    const item = state.queue[state.currentIndex];
    if (!item) return;
    const reqRelPath = item.rel_path;
    const btn = $("btnAiAdviseClip");
    const orig = btn.innerHTML;
    state.aiClipBusy = true;
    btn.disabled = true;
    btn.innerHTML = `<svg class="ico ico-xs"><use href="#ico-sparkles"/></svg><span>诊断中...</span>`;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(reqTaskId)}/ai/advise_clip`, {
        method: "POST",
        body: JSON.stringify({ rel_path: reqRelPath }),
      });
      if (state.activeTaskId !== reqTaskId) return;
      if (res.item) {
        const targetIdx = state.queue.findIndex((x) => x.rel_path === reqRelPath);
        if (targetIdx >= 0) {
          state.queue[targetIdx] = res.item;
          updateQueueSidebarRow(targetIdx);
          if (state.currentIndex === targetIdx) {
            renderClipAiBox(res.item);
          }
        }
      }
      if (res.stats) {
        state.stats = res.stats;
        renderDashboard(state.stats);
      }
      toast(`Gemini 建议：${res.item?.ai_analysis?.suggested_label || "完成"}`, "info", 2200);
    } catch (err) {
      toast(err.message, "error", 4500);
    } finally {
      state.aiClipBusy = false;
      btn.disabled = false;
      btn.innerHTML = orig;
      btn.blur();
    }
  }

  async function refreshAiConfig() {
    try {
      const res = await api("/api/ai/config");
      state.aiConfig = res.config || {};
      state.aiQuota = res.quota || null;
      const btn = $("btnOpenSettings");
      const txt = $("hdrAiStatusText");
      const dot = $("hdrSettingsDot");
      if (state.aiConfig.has_api_key) {
        if (btn) btn.classList.add("is-configured");
        if (txt) txt.textContent = `${state.aiConfig.model}`;
        if (dot) dot.classList.add("is-ready");
      } else {
        if (btn) btn.classList.remove("is-configured");
        if (txt) txt.textContent = "未配 AI";
        if (dot) dot.classList.remove("is-ready");
      }
    } catch (_) {}
  }

  function getUpstreamCacheKey() {
    const p = $("aiCfgProtocol")?.value || "gemini_decisions";
    const u = ($("aiCfgBaseUrl")?.value || "").trim().replace(/\/+$/, "");
    return `${p}|${u}`;
  }

  function loadCachedUpstreamModels() {
    try {
      const raw = JSON.parse(localStorage.getItem("audio_studio_upstream_models_v1") || "{}");
      const entry = raw[getUpstreamCacheKey()];
      if (entry && Array.isArray(entry.models)) {
        state.upstreamModels = entry.models;
        state.upstreamEndpoint = entry.endpoint || "";
        return true;
      }
    } catch (_) {}
    state.upstreamModels = [];
    state.upstreamEndpoint = "";
    return false;
  }

  function saveCachedUpstreamModels(models, endpoint) {
    try {
      const raw = JSON.parse(localStorage.getItem("audio_studio_upstream_models_v1") || "{}");
      raw[getUpstreamCacheKey()] = { models, endpoint, saved_at: Date.now() };
      localStorage.setItem("audio_studio_upstream_models_v1", JSON.stringify(raw));
    } catch (_) {}
  }

  function syncSelectedModelBadge() {
    const val = ($("aiCfgModel")?.value || "").trim();
    const badge = $("aiSelectedModelBadge");
    if (badge) {
      badge.textContent = val || "未填写";
      badge.className = val ? "badge badge-info mono" : "badge badge-muted mono";
    }
    updateAiEndpointPreview();
  }

  function updateAiEndpointPreview() {
    const el = $("aiCfgEndpointPreview");
    if (!el) return;
    const p = $("aiCfgProtocol")?.value || "gemini_decisions";
    const rawUrl = ($("aiCfgBaseUrl")?.value || "").trim().replace(/\/+$/, "");
    const model = ($("aiCfgModel")?.value || "").trim().replace(/^models\//, "");

    let base = rawUrl || (p === "openai_compat" ? "https://api.openai.com/v1" : "https://generativelanguage.googleapis.com");
    let preview = "";
    if (p === "gemini_decisions") {
      for (const sfx of ["/chat/completions", "/decisions", "/models", "/openai/v1", "/openai", "/v1beta", "/v1"]) {
        if (base.toLowerCase().endsWith(sfx)) base = base.slice(0, -sfx.length).replace(/\/+$/, "");
      }
      preview = `实际请求：POST ${base}/v1beta/decisions · 鉴权：x-goog-api-key`;
    } else if (p === "gemini_native") {
      for (const sfx of ["/chat/completions", "/decisions", "/models", "/openai/v1", "/openai"]) {
        if (base.toLowerCase().endsWith(sfx)) base = base.slice(0, -sfx.length).replace(/\/+$/, "");
      }
      const vBase = base.toLowerCase().endsWith("/v1beta") || base.toLowerCase().endsWith("/v1") ? base : `${base}/v1beta`;
      preview = `实际请求：POST ${vBase}/models/${model || "<model>"}:generateContent · 鉴权：x-goog-api-key`;
    } else {
      for (const sfx of ["/chat/completions", "/models"]) {
        if (base.toLowerCase().endsWith(sfx)) base = base.slice(0, -sfx.length).replace(/\/+$/, "");
      }
      const low = base.toLowerCase();
      const vBase = low.endsWith("/v1") || low.endsWith("/v1beta/openai") || low.endsWith("/openai") ? base : `${base}/v1`;
      preview = `实际请求：POST ${vBase}/chat/completions · 鉴权：Bearer`;
    }

    const isDecisionModel =
      model.toLowerCase().includes("decision") ||
      (state.upstreamModels || []).some(
        (m) => m.id === model && Array.isArray(m.methods) && m.methods.includes("createDecision")
      );
    const knownUpstream = (state.upstreamModels || []).find((m) => m.id === model);
    const knownNonDecision =
      knownUpstream && Array.isArray(knownUpstream.methods) && knownUpstream.methods.length > 0 && !knownUpstream.methods.includes("createDecision");

    if (isDecisionModel && p !== "gemini_decisions") {
      el.style.color = "var(--warn)";
      el.textContent = `⚠ 协议冲突：「${model}」是专用决策模型，必须选第 1 项「Google Gemini Decisions API」（CF Worker 反代也选第 1 项）。`;
    } else if (p === "gemini_decisions" && model && (knownNonDecision || !isDecisionModel)) {
      el.style.color = "var(--warn)";
      el.textContent = `⚠ 模型与协议不匹配：/v1beta/decisions 仅支持 createDecision 决策模型（如 gemini-decision-2 / gemini-decision-1）；若要调用「${model}」请切到第 2 项「Google 生成式 REST」。`;
    } else {
      el.style.color = "";
      el.textContent = preview;
    }
  }

  function setAiModelMode(mode = "manual") {
    state.aiModelMode = mode === "upstream" ? "upstream" : "manual";
    $("btnModelModeManual").classList.toggle("active", state.aiModelMode === "manual");
    $("btnModelModeUpstream").classList.toggle("active", state.aiModelMode === "upstream");
    $("aiModelManualPane").classList.toggle("hidden", state.aiModelMode !== "manual");
    $("aiModelUpstreamPane").classList.toggle("hidden", state.aiModelMode !== "upstream");
    if (state.aiModelMode === "upstream") {
      renderUpstreamModelList();
    }
  }

  function renderUpstreamModelList() {
    const box = $("aiUpstreamList");
    const status = $("aiUpstreamStatus");
    if (!box) return;
    const all = state.upstreamModels || [];
    const current = ($("aiCfgModel")?.value || "").trim();
    const q = ($("aiModelSearch")?.value || "").trim().toLowerCase();

    if (!all.length) {
      if (status) {
        status.className = "badge badge-muted mono";
        status.textContent = "尚未拉取";
      }
      box.innerHTML = `<div class="model-upstream-empty">点击「GET 拉取上游列表」，直接获取当前接口返回的全部可用模型（不塞硬编码假预设）。</div>`;
      return;
    }

    const filtered = q
      ? all.filter((m) => `${m.id || ""} ${m.display_name || ""}`.toLowerCase().includes(q))
      : all.slice();

    const curProto = $("aiCfgProtocol")?.value || "gemini_decisions";
    const isDecCapable = (m) =>
      (Array.isArray(m.methods) && m.methods.includes("createDecision")) ||
      String(m.id || "").toLowerCase().includes("decision");
    const isGenCapable = (m) =>
      !Array.isArray(m.methods) || !m.methods.length || m.methods.includes("generateContent");

    // Pin models compatible with the currently selected protocol to the top (zero hardcoded items)
    if (curProto === "gemini_decisions") {
      filtered.sort((a, b) => Number(isDecCapable(b)) - Number(isDecCapable(a)));
    } else if (curProto === "gemini_native") {
      filtered.sort((a, b) => Number(isGenCapable(b)) - Number(isGenCapable(a)));
    }

    const compatCount =
      curProto === "gemini_decisions"
        ? all.filter(isDecCapable).length
        : curProto === "gemini_native"
          ? all.filter(isGenCapable).length
          : all.length;

    if (status) {
      status.className = "badge badge-good mono";
      if (q) {
        status.textContent = `${filtered.length} / ${all.length} 个`;
      } else if (curProto === "gemini_decisions" && compatCount > 0) {
        status.textContent = `共 ${all.length} 个 · ${compatCount} 个决策模型已置顶`;
      } else {
        status.textContent = `共 ${all.length} 个`;
      }
      status.title = state.upstreamEndpoint ? `GET ${state.upstreamEndpoint}` : "";
    }

    if (!filtered.length) {
      box.innerHTML = `<div class="model-upstream-empty">没有匹配「${escapeHtml(q)}」的上游模型</div>`;
      return;
    }

    box.innerHTML = filtered
      .map((m) => {
        const isSel = m.id === current;
        const disp = m.display_name && m.display_name !== m.id ? m.display_name : "";
        const decOk = isDecCapable(m);
        const genOk = isGenCapable(m);
        const incompatible =
          (curProto === "gemini_decisions" && !decOk && Array.isArray(m.methods) && m.methods.length > 0) ||
          (curProto === "gemini_native" && !genOk);
        let methodTag = "";
        if (decOk && curProto === "gemini_decisions") {
          methodTag = `<span class="badge badge-info mono" style="font-size:10px">createDecision · 兼容</span>`;
        } else if (Array.isArray(m.methods) && m.methods.length) {
          methodTag = `<span class="badge badge-muted mono" style="font-size:10px">${escapeHtml(m.methods[0])}${incompatible ? " · 不适配当前协议" : ""}</span>`;
        }
        const checkSvg = isSel ? `<svg class="ico ico-sm ico-cyan"><use href="#ico-check"/></svg>` : "";
        return `
          <button class="model-upstream-item ${isSel ? "selected" : ""}" style="${incompatible ? "opacity:0.55" : ""}" data-model-id="${escapeHtml(m.id)}" type="button">
            <span class="mui-left">
              <span class="mui-id">${escapeHtml(m.id)}</span>
              ${disp ? `<span class="mui-disp">${escapeHtml(disp)}</span>` : ""}
            </span>
            <span class="mui-right">${methodTag}${checkSvg}</span>
          </button>
        `;
      })
      .join("");
  }

  // ==================== Appearance, Themes & Wallpaper ====================

  function normalizeUiPrefsClient(raw) {
    const src = raw && typeof raw === "object" ? raw : {};
    const validThemes = ["dark", "light", "warm", "oled"];
    const theme = validThemes.includes(src.theme) ? src.theme : "dark";
    const bg_image_path = String(src.bg_image_path || "").trim();
    const bg_overlay = Math.max(20, Math.min(92, Number(src.bg_overlay ?? 68) || 68));
    const card_opacity = Math.max(55, Math.min(98, Number(src.card_opacity ?? 86) || 86));
    const glass_blur = Math.max(0, Math.min(24, Number(src.glass_blur ?? 14)));
    const bg_fit = src.bg_fit === "contain" ? "contain" : "cover";
    return { theme, bg_image_path, bg_overlay, card_opacity, glass_blur, bg_fit };
  }

  function applyUiPrefsToDom(prefs, cacheToLocal = true) {
    const p = normalizeUiPrefsClient(prefs);
    state.uiPrefs = p;
    document.documentElement.dataset.theme = p.theme;
    if (p.theme !== "light") {
      state.lastDarkTheme = p.theme;
      localStorage.setItem("audio_studio_last_dark_theme", p.theme);
    }

    const rootStyle = document.documentElement.style;
    rootStyle.setProperty("--bg-overlay-alpha", (p.bg_overlay / 100).toFixed(2));
    rootStyle.setProperty("--card-alpha", (p.card_opacity / 100).toFixed(2));
    rootStyle.setProperty("--glass-blur", `${p.glass_blur}px`);
    rootStyle.setProperty("--bg-fit", p.bg_fit);

    const wpLayer = $("wallpaperLayer");
    if (p.bg_image_path) {
      const url = `/api/ui/wallpaper?path=${encodeURIComponent(p.bg_image_path)}`;
      if (wpLayer) wpLayer.style.backgroundImage = `url("${url}")`;
      document.body.classList.add("has-wallpaper");
    } else {
      if (wpLayer) wpLayer.style.backgroundImage = "";
      document.body.classList.remove("has-wallpaper");
    }

    const icoUse = $("icoQuickTheme")?.querySelector("use");
    if (icoUse) {
      icoUse.setAttribute("href", p.theme === "light" ? "#ico-moon" : "#ico-sun");
    }

    if (cacheToLocal) {
      try {
        localStorage.setItem("audio_studio_ui_prefs", JSON.stringify(p));
      } catch (_) {}
    }

    if (state.activeTab === "review") {
      requestAnimationFrame(() => drawWaveform());
    }
  }

  function syncAppearanceControls(prefs) {
    const p = normalizeUiPrefsClient(prefs);
    document.querySelectorAll(".theme-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.themeChoice === p.theme);
    });
    if ($("uiBgPath")) $("uiBgPath").value = p.bg_image_path || "";
    if ($("uiBgOverlay")) $("uiBgOverlay").value = String(p.bg_overlay);
    if ($("uiBgOverlayVal")) $("uiBgOverlayVal").textContent = `${p.bg_overlay}%`;
    if ($("uiCardOpacity")) $("uiCardOpacity").value = String(p.card_opacity);
    if ($("uiCardOpacityVal")) $("uiCardOpacityVal").textContent = `${p.card_opacity}%`;
    if ($("uiGlassBlur")) $("uiGlassBlur").value = String(p.glass_blur);
    if ($("uiGlassBlurVal")) $("uiGlassBlurVal").textContent = `${p.glass_blur}px`;
    if ($("uiBgFit")) $("uiBgFit").value = p.bg_fit;
  }

  function readAppearanceForm() {
    const activeCard = document.querySelector(".theme-card.active");
    return normalizeUiPrefsClient({
      theme: activeCard ? activeCard.dataset.themeChoice : state.uiPrefs.theme,
      bg_image_path: ($("uiBgPath")?.value || "").trim(),
      bg_overlay: Number($("uiBgOverlay")?.value ?? 68),
      card_opacity: Number($("uiCardOpacity")?.value ?? 86),
      glass_blur: Number($("uiGlassBlur")?.value ?? 14),
      bg_fit: $("uiBgFit")?.value || "cover",
    });
  }

  async function initUiPrefs() {
    try {
      const cached = JSON.parse(localStorage.getItem("audio_studio_ui_prefs") || "null");
      if (cached) {
        state.uiPrefsSaved = normalizeUiPrefsClient(cached);
        applyUiPrefsToDom(state.uiPrefsSaved, false);
      }
    } catch (_) {}

    try {
      const res = await api("/api/ui/prefs");
      if (res && res.prefs) {
        const p = normalizeUiPrefsClient(res.prefs);
        if (res.prefs.bg_image_path && res.prefs.bg_exists === false) {
          p.bg_image_path = "";
        }
        state.uiPrefsSaved = p;
        applyUiPrefsToDom(p, true);
        syncAppearanceControls(p);
      }
    } catch (_) {}
  }

  function syncUiPrefsToControls() {
    if ($("chkAutoPlay")) $("chkAutoPlay").checked = state.autoPlayNext;
    if ($("prefAutoPlay")) $("prefAutoPlay").checked = state.autoPlayNext;
    if ($("prefDriftEvery")) $("prefDriftEvery").value = String(state.driftRemindEvery);
    if ($("prefWavePrefetch")) $("prefWavePrefetch").value = String(state.waveformPrefetchCount);
    updateSessionBadge();
  }

  async function loadEnvInfo() {
    const box = $("envSummaryGrid");
    if (!box) return;
    box.innerHTML = `<p class="hint-text">正在读取系统运行环境与包信息...</p>`;
    try {
      const env = await api("/api/env");
      const pkgRows = (env.packages || [])
        .map(
          (p) => `
          <tr>
            <td class="mono"><strong>${escapeHtml(p.name)}</strong></td>
            <td class="mono" style="color:var(--good)">${escapeHtml(p.version)}</td>
            <td>${escapeHtml(p.role)}</td>
          </tr>`
        )
        .join("");
      box.innerHTML = `
        <div class="env-card">
          <div class="env-kv-row"><span>Python 包管理模式</span><code>${escapeHtml(env.python_pkg_strategy)}</code></div>
          <div class="env-kv-row"><span>前端打包 / 构建工具</span><code>${escapeHtml(env.frontend_pkg_strategy)}</code></div>
          <div class="env-kv-row"><span>Python 版本与系统</span><code>Python ${escapeHtml(env.python_version)} · ${escapeHtml(env.platform)}</code></div>
          <div class="env-kv-row"><span>解释器路径</span><code>${escapeHtml(env.python_executable)}</code></div>
          <div class="env-kv-row"><span>网络代理支持</span><code>${escapeHtml(env.proxy_support)}</code></div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>已挂载核心库</th><th>当前版本</th><th>职责（零额外 pip/uv 安装）</th></tr></thead>
            <tbody>${pkgRows}</tbody>
          </table>
        </div>`;
    } catch (err) {
      box.innerHTML = `<p class="hint-text" style="color:var(--danger)">读取环境失败: ${escapeHtml(err.message)}</p>`;
    }
  }

  function switchSettingsTab(tabName = "ai") {
    state.activeSettingsTab = tabName;
    document.querySelectorAll(".settings-tab").forEach((t) => {
      t.classList.toggle("active", t.dataset.stab === tabName);
    });
    document.querySelectorAll(".settings-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `settings-panel-${tabName}`);
    });
    $("settingsFooterAi").classList.toggle("hidden", tabName !== "ai");
    if ($("settingsFooterExtScorer")) $("settingsFooterExtScorer").classList.toggle("hidden", tabName !== "extscorer");
    $("settingsFooterAppearance").classList.toggle("hidden", tabName !== "appearance");
    $("settingsFooterReview").classList.toggle("hidden", tabName !== "review");
    $("settingsFooterEnv").classList.toggle("hidden", tabName !== "env");
    if (tabName === "env") loadEnvInfo();
    if (tabName === "extscorer") loadExternalScorerConfigIntoUI();
    if (tabName === "appearance") syncAppearanceControls(state.uiPrefs);
  }

  function syncExtModeFields() {
    const mode = $("extCfgMode") ? $("extCfgMode").value : "disabled";
    if ($("extCfgCmdWrap")) $("extCfgCmdWrap").classList.toggle("hidden", mode === "http_json");
    if ($("extCfgUrlWrap")) $("extCfgUrlWrap").classList.toggle("hidden", mode !== "http_json");
  }

  function updateDashExtScorerBadge() {
    const cfg = state.extScorerConfig;
    const badge = $("dashExtScoreBadge");
    if (!badge) return;
    if (!cfg || cfg.mode === "disabled") {
      badge.className = "badge badge-muted";
      badge.textContent = "未启用";
    } else {
      badge.className = "badge badge-good";
      badge.textContent = `${cfg.name || "外部模型"} (${cfg.mode === "http_json" ? "HTTP" : "CLI"})`;
    }
  }

  async function refreshExternalScorerConfig() {
    try {
      const res = await api("/api/external_scorer/config");
      state.extScorerConfig = res.config || null;
      updateDashExtScorerBadge();
    } catch (_) {}
  }

  async function loadExternalScorerConfigIntoUI() {
    await refreshExternalScorerConfig();
    const cfg = state.extScorerConfig || {};
    if ($("extCfgMode")) $("extCfgMode").value = cfg.mode || "disabled";
    if ($("extCfgName")) $("extCfgName").value = cfg.name || "本地自定义声学模型";
    if ($("extCfgCommand")) $("extCfgCommand").value = cfg.command || "python scorers/example_scorer.py";
    if ($("extCfgUrl")) $("extCfgUrl").value = cfg.endpoint_url || "http://127.0.0.1:8123/score";
    if ($("extCfgBatchSize")) $("extCfgBatchSize").value = String(cfg.batch_size ?? 48);
    if ($("extCfgTimeout")) $("extCfgTimeout").value = String(cfg.timeout_sec ?? 120);
    if ($("extCfgExtraArgs")) $("extCfgExtraArgs").value = cfg.extra_args || "";
    if ($("extCfgTestResult")) $("extCfgTestResult").classList.add("hidden");
    syncExtModeFields();
  }

  function readExternalScorerForm() {
    return {
      mode: $("extCfgMode").value,
      name: $("extCfgName").value.trim() || "本地自定义声学模型",
      command: $("extCfgCommand").value.trim(),
      endpoint_url: $("extCfgUrl").value.trim(),
      batch_size: Number($("extCfgBatchSize").value || 48),
      timeout_sec: Number($("extCfgTimeout").value || 120),
      extra_args: $("extCfgExtraArgs").value.trim(),
    };
  }

  function stopExtScorePolling() {
    if (state.extScorePollTimer) {
      clearTimeout(state.extScorePollTimer);
      state.extScorePollTimer = null;
    }
  }

  function renderExtScoreStatus(job) {
    const wrap = $("dashExtProgressWrap");
    const stopBtn = $("btnDashStopExtScore");
    const runBtn = $("btnDashRunExtScore");
    if (!wrap) return;
    if (!job || (!job.running && !job.total && !job.error)) {
      wrap.classList.add("hidden");
      if (stopBtn) stopBtn.classList.add("hidden");
      if (runBtn) runBtn.disabled = false;
      updateDashExtScorerBadge();
      return;
    }
    wrap.classList.remove("hidden");
    if (stopBtn) stopBtn.classList.toggle("hidden", !job.running);
    if (runBtn) runBtn.disabled = Boolean(job.running);
    $("dashExtProgressBar").style.width = `${Math.min(100, Math.max(0, Number(job.percent || 0)))}%`;
    $("dashExtStatusText").textContent = job.error ? `错误：${job.error}` : (job.current_file || "处理中...");
    $("dashExtStatusDetail").textContent = `${job.done || 0} / ${job.total || 0} (${job.elapsed_sec || 0}s)`;
    const badge = $("dashExtScoreBadge");
    if (badge) {
      if (job.running) {
        badge.className = "badge badge-warn";
        badge.textContent = `打分中 ${job.done || 0}/${job.total || 0}`;
      } else if (job.error) {
        badge.className = "badge badge-danger";
        badge.textContent = "打分失败";
      } else {
        badge.className = "badge badge-good";
        badge.textContent = `已完成 ${job.done || 0} 条`;
      }
    }
  }

  function startExtScorePolling() {
    stopExtScorePolling();
    const taskId = state.activeTaskId;
    if (!taskId) return;
    let errCount = 0;
    const poll = async () => {
      if (state.activeTaskId !== taskId) return;
      try {
        const res = await api(`/api/tasks/${encodeURIComponent(taskId)}/external_score/status`);
        if (state.activeTaskId !== taskId) return;
        errCount = 0;
        renderExtScoreStatus(res.job);
        if (res.stats) {
          state.stats = res.stats;
          renderDashboard(state.stats);
        }
        if (!res.job || !res.job.running) {
          stopExtScorePolling();
          if (res.job && res.job.error) {
            toast(`外部打分失败: ${res.job.error}`, "error", 5000);
          } else {
            toast("外部声学模型批量打分完成", "good", 3500);
            await loadReviewQueue($("revGroupSelect").value, "", false);
          }
          return;
        }
      } catch (err) {
        errCount += 1;
        if (errCount >= 3) {
          stopExtScorePolling();
          toast(`外部打分状态轮询中断: ${err.message}`, "error", 4500);
          return;
        }
      }
      if (state.activeTaskId === taskId) {
        state.extScorePollTimer = setTimeout(poll, 800);
      }
    };
    state.extScorePollTimer = setTimeout(poll, 800);
  }

  async function openSettingsModal(tabName = "ai") {
    switchSettingsTab(tabName);
    syncUiPrefsToControls();
    syncAppearanceControls(state.uiPrefsSaved);
    $("settingsModal").classList.remove("hidden");
    await refreshAiConfig();
    const cfg = state.aiConfig || {};
    $("aiCfgProtocol").value = cfg.protocol || "gemini_decisions";
    $("aiCfgTimeout").value = cfg.timeout_sec || 90;
    $("aiCfgBaseUrl").value = cfg.base_url || "https://generativelanguage.googleapis.com";
    $("aiCfgApiKey").value = "";
    $("aiCfgProxyUrl").value = cfg.proxy_url || "";
    $("aiCfgModel").value = cfg.model || "";
    const rtPct = Math.round(Number(cfg.reverb_reject_threshold ?? 0.85) * 100);
    $("aiCfgReverbThresh").value = String(rtPct);
    $("aiCfgReverbThreshVal").textContent = `${rtPct}%`;
    $("aiCfgReverbThreshWrap").classList.toggle("hidden", $("aiCfgProtocol").value !== "gemini_decisions");
    $("aiCfgRpmLimit").value = String(cfg.rpm_limit ?? 200);
    $("aiCfgTpmLimit").value = String(cfg.tpm_limit ?? 50000);
    $("aiCfgRpdLimit").value = String(cfg.rpd_limit ?? 10000);
    renderQuotaTodayText(state.aiQuota);
    $("aiModelSearch").value = "";
    $("aiCfgTestResult").classList.add("hidden");

    const kStatus = $("aiCfgKeyStatus");
    if (cfg.has_api_key) {
      kStatus.className = "badge badge-good";
      kStatus.textContent =
        cfg.api_key_source && cfg.api_key_source.startsWith("env:")
          ? `环境变量 (${cfg.api_key_masked})`
          : `已保存 (${cfg.api_key_masked})`;
    } else {
      kStatus.className = "badge badge-muted";
      kStatus.textContent = "未保存";
    }
    syncSelectedModelBadge();
    loadCachedUpstreamModels();
    setAiModelMode("manual");
  }

  function openAiConfigModal() {
    return openSettingsModal("ai");
  }

  function closeSettingsModal(revertAppearance = true) {
    $("settingsModal").classList.add("hidden");
    if (revertAppearance) {
      applyUiPrefsToDom(state.uiPrefsSaved, false);
    }
  }

  function renderQuotaTodayText(q) {
    const el = $("aiQuotaTodayText");
    if (!el) return;
    if (!q) {
      el.textContent = "今日用量：0 次（刷新后更新）";
      return;
    }
    const rpdLim = q.rpd_limit > 0 ? ` / ${Number(q.rpd_limit).toLocaleString()}` : "（不限）";
    const tokK = (Number(q.tokens_today || 0) / 1000).toFixed(1);
    const tpmPart = q.tpm_limit > 0 ? ` · 近60秒 ${(Number(q.tpm_used || 0) / 1000).toFixed(1)}K/${(Number(q.tpm_limit) / 1000).toFixed(0)}K TPM` : "";
    el.textContent = `今日（${q.model || "--"}）：${Number(q.rpd_used || 0).toLocaleString()}${rpdLim} 次 · ${tokK}K tok${tpmPart}`;
  }

  function formatQuotaInline(q) {
    if (!q) return "";
    const parts = [];
    if (q.tpm_limit > 0) {
      parts.push(`TPM ${(Number(q.tpm_used || 0) / 1000).toFixed(1)}K/${(Number(q.tpm_limit) / 1000).toFixed(0)}K`);
    }
    if (q.rpd_limit > 0) {
      parts.push(`今日 ${q.rpd_used || 0}/${(Number(q.rpd_limit) / 1000).toFixed(0)}K`);
    }
    if (q.throttled) {
      parts.push(q.cooldown_sec > 0 ? `429退避 ${q.cooldown_sec}s` : "控速等待TPM窗口");
    }
    return parts.length ? ` · ${parts.join(" · ")}` : "";
  }

  function readAiConfigForm(includeKey = true) {
    const out = {
      protocol: $("aiCfgProtocol").value,
      base_url: $("aiCfgBaseUrl").value.trim(),
      model: $("aiCfgModel").value.trim(),
      proxy_url: $("aiCfgProxyUrl").value.trim(),
      timeout_sec: Number($("aiCfgTimeout").value) || 90,
      reverb_reject_threshold: Number($("aiCfgReverbThresh").value || 85) / 100.0,
      rpm_limit: Math.max(0, Number($("aiCfgRpmLimit").value ?? 200) || 0),
      tpm_limit: Math.max(0, Number($("aiCfgTpmLimit").value ?? 50000) || 0),
      rpd_limit: Math.max(0, Number($("aiCfgRpdLimit").value ?? 10000) || 0),
    };
    const keyVal = $("aiCfgApiKey").value.trim();
    if (includeKey && keyVal) out.api_key = keyVal;
    return out;
  }

  function stopAiBatchPolling() {
    if (state.aiPollTimer) {
      clearTimeout(state.aiPollTimer);
      state.aiPollTimer = null;
    }
  }

  function renderAiBatchStatus(st) {
    const wrap = $("dashAiProgressWrap");
    const stopBtn = $("btnDashStopAiBatch");
    if (stopBtn) stopBtn.classList.toggle("hidden", !(st && st.running));
    if (!st || (!st.running && st.done === 0 && !st.last_error)) {
      wrap.classList.add("hidden");
      $("dashAiBatchBadge").className = "badge badge-muted";
      $("dashAiBatchBadge").textContent = "就绪";
      return;
    }
    wrap.classList.remove("hidden");
    const pct = Number(st.percent || 0).toFixed(1);
    $("dashAiProgressBar").style.width = `${pct}%`;
    const qInline = st.running ? formatQuotaInline(st.quota) : "";
    $("dashAiStatusDetail").textContent = `${st.done} / ${st.total} (${pct}%) · 失败 ${st.failed || 0} · ${st.elapsed_sec}s${qInline}`;
    if (st.running) {
      $("dashAiBatchBadge").className = st.quota && st.quota.throttled ? "badge badge-warn" : "badge badge-info";
      $("dashAiBatchBadge").textContent = st.quota && st.quota.throttled ? `控速中 ${pct}%` : `运行中 ${pct}%`;
      $("dashAiStatusText").textContent =
        st.quota && st.quota.throttled
          ? `等待 TPM 窗口防 429（当前: ${st.current_file || "..."}）`
          : `Gemini 诊断中: ${st.current_file || "..."}`;
    } else {
      $("dashAiBatchBadge").className = st.last_error ? "badge badge-warn" : "badge badge-good";
      $("dashAiBatchBadge").textContent = st.last_error ? "含部分报错" : "已完成";
      $("dashAiStatusText").textContent = st.last_error
        ? `${st.current_file || "结束"}（最近报错: ${st.last_error}）`
        : st.current_file || "批量诊断完成";
    }
  }

  function startAiBatchPolling() {
    stopAiBatchPolling();
    const taskId = state.activeTaskId;
    if (!taskId) return;
    let errCount = 0;
    const poll = async () => {
      if (state.activeTaskId !== taskId) return;
      try {
        const res = await api(`/api/tasks/${encodeURIComponent(taskId)}/ai/batch/status`);
        if (state.activeTaskId !== taskId) return;
        errCount = 0;
        renderAiBatchStatus(res.ai_batch);
        if (res.stats) {
          state.stats = res.stats;
          renderDashboard(state.stats);
        }
        if (!res.ai_batch.running) {
          stopAiBatchPolling();
          await loadReviewQueue($("revGroupSelect").value, state.queue[state.currentIndex]?.rel_path || "", false);
          toast("Gemini 批量切片预审完成", "good");
          return;
        }
      } catch (err) {
        errCount += 1;
        if (errCount >= 3) {
          stopAiBatchPolling();
          toast(`批量 AI 状态轮询中断: ${err.message}`, "error", 4500);
          return;
        }
      }
      if (state.activeTaskId === taskId) {
        state.aiPollTimer = setTimeout(poll, 900);
      }
    };
    state.aiPollTimer = setTimeout(poll, 900);
  }

  // ==================== Tab 4: Separated Vocal Stem Inspector ====================

  async function refreshStemSessions(selectId = null) {
    try {
      const res = await api("/api/stems/sessions");
      state.stemSessions = res.sessions || [];
      const sel = $("stemSessionSelect");
      sel.innerHTML =
        `<option value="">-- 请选择或右侧新建干音文件夹 (${state.stemSessions.length}) --</option>` +
        state.stemSessions
          .map(
            (s) =>
              `<option value="${escapeHtml(s.session_id)}">${escapeHtml(s.name)} · ${s.total_count}首 (已验${s.ai_done_count}/脏${s.dirty_count})</option>`
          )
          .join("");
      const target =
        selectId && state.stemSessions.some((s) => s.session_id === selectId)
          ? selectId
          : state.stemSessions.some((s) => s.session_id === state.activeStemSessionId)
          ? state.activeStemSessionId
          : state.stemSessions[0]?.session_id || "";
      if (target) {
        sel.value = target;
        await loadStemSession(target);
      } else {
        state.activeStemSessionId = "";
        $("stemEmptyNotice").classList.remove("hidden");
        $("stemMainPanel").classList.add("hidden");
      }
    } catch (_) {}
  }

  async function loadStemSession(sessionId) {
    if (!sessionId) return;
    const seq = ++state.stemLoadSeq;
    stopStemPolling();
    state.activeStemSessionId = sessionId;
    localStorage.setItem("audio_studio_last_stem_session", sessionId);
    try {
      const res = await api(`/api/stems/sessions/${encodeURIComponent(sessionId)}`);
      if (seq !== state.stemLoadSeq || state.activeStemSessionId !== sessionId) return;
      state.stemItems = res.items || [];
      state.stemStats = res.stats || {};
      state.stemLastUpdatedAt = res.session?.updated_at || "";
      $("stemEmptyNotice").classList.add("hidden");
      $("stemMainPanel").classList.remove("hidden");
      renderStemCounts();
      renderStemTable();
      renderStemWorkStatus(res.work);
      if (res.work && res.work.running) {
        startStemPolling();
      }
    } catch (err) {
      if (seq === state.stemLoadSeq) {
        toast(`加载干音批次失败: ${err.message}`, "error");
      }
    }
  }

  function renderStemCounts() {
    const st = state.stemStats || {};
    const fmtDur = (sec) => (Number(sec) > 0 ? ` · ${(Number(sec) / 60).toFixed(1)}m` : "");
    $("sCntAll").textContent = String(st.total || 0);
    $("sCntUn").textContent = String(st.uninspected || 0);
    $("sCntKeep").textContent = String(st.keep_clean || 0);
    $("sCntCaution").textContent = String(st.caution_partial || 0);
    $("sCntReject").textContent = String(st.reject_dirty || 0);
    $("sDurKeep").textContent = fmtDur(st.keep_clean_sec);
    $("sDurCaution").textContent = fmtDur(st.caution_partial_sec);
    $("sDurReject").textContent = fmtDur(st.reject_dirty_sec);
  }

  function getFilteredSortedStemItems() {
    const items = state.stemItems || [];
    const q = state.stemSearchText.trim().toLowerCase();
    const filtered = items.filter((it) => {
      const av = it.ai_verdict || {};
      const eff = it.manual_decision || av.recommendation || "uninspected";
      if (state.stemFilterMode !== "all" && eff !== state.stemFilterMode) return false;
      if (q) {
        const hay = `${it.rel_path || ""} ${av.summary || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const mode = state.stemSortMode || "name";
    if (mode === "reverb_desc") {
      filtered.sort((a, b) => {
        const sa = a.ai_verdict?.reverb_score ?? -1;
        const sb = b.ai_verdict?.reverb_score ?? -1;
        return sb - sa;
      });
    } else if (mode === "sm_desc") {
      filtered.sort((a, b) => (b.side_mid_db ?? -999) - (a.side_mid_db ?? -999));
    } else if (mode === "tail_desc") {
      filtered.sort((a, b) => (b.tail_decay_db ?? -999) - (a.tail_decay_db ?? -999));
    } else if (mode === "dur_desc") {
      filtered.sort((a, b) => Number(b.duration_sec || 0) - Number(a.duration_sec || 0));
    }
    return filtered;
  }

  function renderStemTable() {
    const tbody = $("stemTableBody");
    const items = state.stemItems || [];
    const filtered = getFilteredSortedStemItems();

    if (!items.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">请点击上方「1. CPU 物理预扫」加载干音文件</td></tr>`;
      return;
    }
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">当前筛选下没有匹配的干音曲目</td></tr>`;
      return;
    }

    const revBadge = {
      none: ["无混响", "badge-good"],
      slight: ["极微混响", "badge-info"],
      moderate: ["明显混响", "badge-warn"],
      heavy: ["重混响", "badge-danger"],
    };
    const harmBadge = {
      none: ["纯单人主唱", "badge-good"],
      partial: ["局部有和声", "badge-warn"],
      heavy: ["大段和声叠音", "badge-danger"],
    };
    const bgmBadge = {
      none: ["干声无漏", "badge-muted"],
      slight: ["微伴奏残余", "badge-warn"],
      obvious: ["明显伴奏漏音", "badge-danger"],
    };

    tbody.innerHTML = filtered
      .map((it) => {
        const av = it.ai_verdict || {};
        const eff = it.manual_decision || av.recommendation || "";
        const rowCls = eff === "reject_dirty" ? "row-blacklisted" : "";
        const smStr = it.side_mid_db !== null && it.side_mid_db !== undefined ? `S/M ${it.side_mid_db}dB` : "单声道";
        const tdStr = it.tail_decay_db !== null && it.tail_decay_db !== undefined ? `尾音 ${it.tail_decay_db}dB` : "--";
        const hfStr = it.hf_cutoff_hz ? `${(it.hf_cutoff_hz / 1000).toFixed(1)}kHz` : "--";

        let verdictHtml = `<span class="badge badge-muted">未 AI 检</span>`;
        if (av.recommendation) {
          const rv = revBadge[av.reverb_level] || [escapeHtml(av.reverb_level), "badge-muted"];
          const hv = harmBadge[av.harmony_level] || [escapeHtml(av.harmony_level), "badge-muted"];
          const bv = bgmBadge[av.bgm_bleed] || [escapeHtml(av.bgm_bleed), "badge-muted"];
          const modeTxt = av.audio_mode === "full_track" ? "整首" : "35s摘要";
          let probMini = "";
          const dp = av.decision_probs;
          if (dp && dp.has_reverb_noul !== undefined) {
            const pPct = Math.max(0, Math.min(100, Number(dp.has_reverb_noul) * 100));
            const pfCls = pPct >= 75 ? "pf-danger" : pPct >= 40 ? "pf-warn" : "pf-good";
            probMini = `<div class="stem-prob-mini" title="Decisions 二分类混响校准概率（0%~100%）：达到设置中「混响强拦阈值」（默认 85%）直接判建议剔除"><span>混响概率 ${pPct.toFixed(0)}%</span><span class="prob-meter-track"><span class="prob-meter-fill ${pfCls}" style="width:${pPct.toFixed(0)}%"></span></span></div>`;
          }
          verdictHtml = `<div class="stem-badges-col">
            <span class="badge ${rv[1]}" title="混响评分（0~10，越低越干）：0~2 极干 · 3~4 微弱房混 · 5~6 明显混响 · 7~10 重度回声">${rv[0]}(${escapeHtml(av.reverb_score ?? "-")})</span>
            <span class="badge ${hv[1]}">${hv[0]}</span>
            <span class="badge ${bv[1]}">${bv[0]}</span>
            <span class="badge badge-muted">${modeTxt}</span>
          </div>${probMini}`;
        }

        const isManual = Boolean(it.manual_decision);
        const rpEnc = escapeHtml(it.rel_path);
        const decHtml = `<div class="stem-decision-group" title="${isManual ? "人工裁决覆盖" : "当前来自 AI 建议（可点按修改）"}">
          <button class="btn btn-secondary btn-xs stem-dec-btn ${eff === "keep_clean" ? "active-keep" : ""}" data-rp="${rpEnc}" data-dec="keep_clean" type="button">保留</button>
          <button class="btn btn-secondary btn-xs stem-dec-btn ${eff === "caution_partial" ? "active-caution" : ""}" data-rp="${rpEnc}" data-dec="caution_partial" type="button">谨慎</button>
          <button class="btn btn-secondary btn-xs stem-dec-btn ${eff === "reject_dirty" ? "active-reject" : ""}" data-rp="${rpEnc}" data-dec="reject_dirty" type="button">拉黑</button>
        </div>`;

        return `<tr class="${rowCls}">
          <td>
            <div style="font-weight:600;word-break:break-all" title="${rpEnc}">${escapeHtml(it.filename)}</div>
            <div class="mono" style="font-size:11px;color:var(--text-muted)">${(Number(it.duration_sec || 0) / 60).toFixed(2)}m (${Math.round(it.duration_sec || 0)}s) · ${it.channels || 1}ch · ${hfStr}</div>
          </td>
          <td>
            <div class="mono" style="font-size:11.5px">${smStr} · ${tdStr}</div>
            <div style="font-size:11px;color:var(--text-muted)">${escapeHtml(it.cpu_reverb_hint || "")}</div>
          </td>
          <td>${verdictHtml}</td>
          <td style="font-size:12px;color:var(--text-secondary)">${escapeHtml(av.summary || (it.error ? `读取失败: ${it.error}` : "待 Gemini 检测"))}</td>
          <td>${decHtml}</td>
          <td>
            <div class="table-action-row">
              <button class="btn btn-secondary btn-xs btn-stem-play" data-rp="${rpEnc}" data-mode="original" type="button" title="播放原干音（支持拖动进度）"><svg class="ico ico-xs"><use href="#ico-play"/></svg>原曲</button>
              <button class="btn btn-secondary btn-xs btn-stem-play" data-rp="${rpEnc}" data-mode="digest" type="button" title="播放发给 Gemini 的 35 秒立体声精华摘要">35s</button>
              <button class="btn btn-accent btn-xs btn-stem-ai-one" data-rp="${rpEnc}" type="button" title="按当前音频模式单独用 Gemini 重检这一首"><svg class="ico ico-xs"><use href="#ico-sparkles"/></svg>检</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
  }

  function renderStemWorkStatus(work) {
    const wrap = $("stemWorkProgressWrap");
    const running = Boolean(work && work.running);
    $("btnStemScanCpu").disabled = running;
    $("btnStemStartAi").disabled = running;
    $("btnStemStopAi").classList.toggle("hidden", !(running && work.phase === "ai"));

    if (!work || (!running && work.done === 0 && !work.last_error)) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const pct = Number(work.percent || 0).toFixed(1);
    $("stemWorkProgressBar").style.width = `${pct}%`;
    const sqInline = running && work.phase === "ai" ? formatQuotaInline(work.quota) : "";
    $("stemWorkStatusDetail").textContent = `${work.done} / ${work.total} (${pct}%) · 失败 ${work.failed || 0} · ${work.elapsed_sec}s${sqInline}`;
    if (running) {
      $("stemWorkStatusText").textContent =
        work.phase === "cpu"
          ? `CPU 物理扫描: ${work.current_file || "..."}`
          : work.quota && work.quota.throttled
            ? `等待 TPM 窗口防 429（当前: ${work.current_file || "..."}）`
            : `Gemini 验毒中: ${work.current_file || "..."}`;
    } else {
      $("stemWorkStatusText").textContent = work.last_error
        ? `${work.current_file || "结束"}（报错: ${work.last_error}）`
        : work.current_file || "任务完成";
    }
  }

  function stopStemPolling() {
    if (state.stemPollTimer) {
      clearTimeout(state.stemPollTimer);
      state.stemPollTimer = null;
    }
  }

  function startStemPolling() {
    stopStemPolling();
    const sessionId = state.activeStemSessionId;
    if (!sessionId) return;
    let errCount = 0;
    const poll = async () => {
      if (state.activeStemSessionId !== sessionId) return;
      try {
        const qs = state.stemLastUpdatedAt ? `?since_updated_at=${encodeURIComponent(state.stemLastUpdatedAt)}` : "";
        const res = await api(`/api/stems/sessions/${encodeURIComponent(sessionId)}/status${qs}`);
        if (state.activeStemSessionId !== sessionId) return;
        errCount = 0;
        renderStemWorkStatus(res.work);
        if (res.changed && Array.isArray(res.items)) {
          state.stemLastUpdatedAt = res.updated_at || "";
          state.stemItems = res.items;
          state.stemStats = res.stats || {};
          renderStemCounts();
          renderStemTable();
        }
        if (!res.work.running) {
          stopStemPolling();
          if (!res.changed) {
            await loadStemSession(sessionId);
          }
          toast(res.work.last_error ? `任务结束（含报错: ${res.work.last_error}）` : "干音批量检测完成", res.work.last_error ? "warn" : "good");
          return;
        }
      } catch (err) {
        errCount += 1;
        if (errCount >= 3) {
          stopStemPolling();
          toast(`干音检测状态轮询中断: ${err.message}`, "error", 4500);
          return;
        }
      }
      if (state.activeStemSessionId === sessionId) {
        state.stemPollTimer = setTimeout(poll, 750);
      }
    };
    state.stemPollTimer = setTimeout(poll, 750);
  }

  // ==================== Export Module ====================

  function syncExportCapControls() {
    const maxOn = $("expEnableMaxDur").checked;
    const highOn = $("expEnableHighCap").checked;
    $("expMaxMin").disabled = !maxOn;
    $("expHighPct").disabled = !highOn;
    const curMin = Number($("expMaxMin").value) || 0;
    const curPct = Number($("expHighPct").value) || 0;
    if ($("expMaxMinPresets")) {
      $("expMaxMinPresets").querySelectorAll(".cap-preset-btn").forEach((btn) => {
        const v = Number(btn.dataset.val);
        btn.classList.toggle("active", v === 0 ? !maxOn : maxOn && Math.abs(curMin - v) < 0.01);
      });
    }
    if ($("expHighPctPresets")) {
      $("expHighPctPresets").querySelectorAll(".cap-preset-btn").forEach((btn) => {
        const v = Number(btn.dataset.val);
        btn.classList.toggle("active", v === 0 ? !highOn : highOn && Math.abs(curPct - v) < 0.01);
      });
    }
  }

  function readExportConfig() {
    return {
      main_pool: $("expMainPool").value,
      enable_max_duration: $("expEnableMaxDur").checked,
      target_max_minutes: Number($("expMaxMin").value) || 15.0,
      enable_high_cap: $("expEnableHighCap").checked,
      high_max_ratio: (Number($("expHighPct").value) || 0) / 100.0,
      target_min_minutes: Number($("expMinMin").value) || 10.0,
      balanced_sampling: $("expBalanced").checked,
      speech_dir: $("expSpeechDir").value.trim(),
      speech_max_ratio: (Number($("expSpeechPct").value) || 0) / 100.0,
      enable_loudness_norm: $("expLoudnessNorm").checked,
      target_lufs: -23.0,
      peak_ceiling_dbfs: -1.0,
    };
  }

  function scheduleExportPreview() {
    if (state.exportPreviewTimer) clearTimeout(state.exportPreviewTimer);
    state.exportPreviewTimer = setTimeout(() => {
      refreshExportPreview();
    }, 280);
  }

  async function refreshExportPreview() {
    if (!state.activeTaskId) return;
    const reqTaskId = state.activeTaskId;
    const seq = ++state.exportPreviewSeq;
    $("expPreviewStatus").textContent = "计算中...";
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(reqTaskId)}/export/preview`, {
        method: "POST",
        body: JSON.stringify({ config: readExportConfig() }),
      });
      if (seq !== state.exportPreviewSeq || state.activeTaskId !== reqTaskId) return;
      renderExportPreview(res);
      $("expPreviewStatus").textContent = "预览已同步";
    } catch (err) {
      if (seq !== state.exportPreviewSeq || state.activeTaskId !== reqTaskId) return;
      $("expPreviewStatus").textContent = "预览失败";
      toast(`预览失败: ${err.message}`, "error");
    }
  }

  function renderExportPreview(data) {
    const ts = data.train_summary || {};
    const bd = ts.breakdown || {};

    const warnBox = $("expWarnings");
    if (data.warnings && data.warnings.length) {
      warnBox.classList.remove("hidden");
      warnBox.innerHTML = data.warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join("");
    } else {
      warnBox.classList.add("hidden");
      warnBox.textContent = "";
    }

    $("preTrainCount").textContent = `${ts.count || 0} 条`;
    const mins = Number(ts.total_duration_min || 0);
    $("preTrainDur").textContent = `${mins.toFixed(2)} 分钟`;

    // Export mode summary pill
    const cfg = data.config || {};
    const modeParts = [];
    if (cfg.enable_max_duration) {
      modeParts.push(`总时长上限 ${Number(cfg.target_max_minutes || 15).toFixed(1)}m`);
    }
    if (cfg.enable_high_cap) {
      modeParts.push(`高音占比上限 ${(Number(cfg.high_max_ratio || 0.2) * 100).toFixed(0)}%`);
    }
    $("expModeSummary").textContent = modeParts.length
      ? `当前模式：启用可选压帽（${modeParts.join(" + ")}）`
      : "当前模式：全量导出所有人耳通过切片（不强行截断）";

    // Render top Health Check Warning Panel (non-blocking)
    const checks = data.health_checks || [];
    const hcList = $("healthCheckList");
    const hcBadge = $("healthCheckBadge");
    if ((ts.count || 0) === 0) {
      hcBadge.className = "badge badge-muted";
      hcBadge.textContent = "暂无可导出切片";
      hcList.innerHTML = `<div class="hint-text">当前尚未筛选出可导出切片，请先在「03 快捷键盲审」按 1 / 3 打标。</div>`;
    } else if (!checks.length) {
      hcBadge.className = "badge badge-good";
      hcBadge.textContent = "体检通过";
      hcList.innerHTML = `<div class="health-item sev-ok"><span class="h-with-ico"><svg class="ico ico-good"><use href="#ico-shield"/></svg>出炉体检通过：高音占比、带宽一致性、单曲均衡度与总时长均在健康范围内，可直接导出。</span></div>`;
    } else {
      const hasDanger = checks.some((c) => c.severity === "danger");
      const hasWarn = checks.some((c) => c.severity === "warn");
      hcBadge.className = `badge ${hasDanger ? "badge-danger" : hasWarn ? "badge-warn" : "badge-info"}`;
      hcBadge.textContent = `发现 ${checks.length} 项提醒（不阻断导出）`;
      hcList.innerHTML = checks
        .map((c) => {
          const sevCls = c.severity === "danger" ? "sev-danger" : c.severity === "warn" ? "sev-warn" : "sev-info";
          const iconSvg =
            c.severity === "danger"
              ? `<svg class="ico ico-sm ico-danger"><use href="#ico-alert"/></svg>`
              : c.severity === "warn"
              ? `<svg class="ico ico-sm ico-warn"><use href="#ico-alert"/></svg>`
              : `<svg class="ico ico-sm ico-cyan"><use href="#ico-sparkles"/></svg>`;
          const actionHtml =
            c.action === "enable_high_cap"
              ? `<button class="btn btn-warning btn-xs btn-hc-enable-high-cap" type="button">一键开启高音上限 (≤20%)</button>`
              : "";
          return `
            <div class="health-item ${sevCls}">
              <div class="health-item-text">
                <div class="health-item-title">${iconSvg}<span>${escapeHtml(c.title)}</span></div>
                <div class="health-item-detail">${escapeHtml(c.detail)}</div>
              </div>
              ${actionHtml}
            </div>
          `;
        })
        .join("");
    }

    // Unified Stacked Composition Bar
    renderStackedBar($("preStackTrack"), null, [
      { label: "中低音主力唱歌", value: bd.main?.duration_sec || 0, cls: "seg-good" },
      { label: "C_干净高音补入", value: bd.high?.duration_sec || 0, cls: "seg-warn" },
      { label: "无 BGM 说话补量", value: bd.speech?.duration_sec || 0, cls: "seg-info" },
    ]);

    renderBarChart($("preBreakdownChart"), [
      {
        label: "中低音主力唱歌",
        value: bd.main?.duration_sec || 0,
        fillClass: "fill-good",
        text: `${bd.main?.count || 0}条 · ${(bd.main?.duration_min || 0).toFixed(2)}m (${((bd.main?.ratio || 0) * 100).toFixed(1)}%)`,
      },
      {
        label: "C_干净高音补入",
        value: bd.high?.duration_sec || 0,
        fillClass: "fill-warn",
        text: `${bd.high?.count || 0}条 · ${(bd.high?.duration_min || 0).toFixed(2)}m (${((bd.high?.ratio || 0) * 100).toFixed(1)}%)`,
      },
      {
        label: "无 BGM 说话补量",
        value: bd.speech?.duration_sec || 0,
        fillClass: "fill-info",
        text: `${bd.speech?.count || 0}条 · ${(bd.speech?.duration_min || 0).toFixed(2)}m (${((bd.speech?.ratio || 0) * 100).toFixed(1)}%)`,
      },
    ]);

    const bw = data.bandwidth_distribution || {};
    renderBarChart(
      $("preBwChart"),
      [
        { k: "le_11_5k", fill: "fill-danger" },
        { k: "11_5k_14k", fill: "fill-warn" },
        { k: "14k_16k", fill: "fill-info" },
        { k: "gt_16k", fill: "fill-good" },
      ].map(({ k, fill }) => {
        const b = bw[k] || { label: k, count: 0, duration_sec: 0, ratio: 0 };
        return {
          label: b.label,
          value: b.duration_sec,
          fillClass: fill,
          text: `${b.count}条 (${(b.ratio * 100).toFixed(1)}%)`,
        };
      })
    );

    const rec = data.recommended_sample_rate || {};
    $("preRecSr").textContent = rec.recommended || "--";
    $("preRecReason").textContent = rec.reason || "";
  }

  function stopExportPolling() {
    if (state.exportPollTimer) {
      clearTimeout(state.exportPollTimer);
      state.exportPollTimer = null;
    }
  }

  function renderExportProgress(st) {
    const wrap = $("expProgressWrap");
    if (!st || (!st.running && st.done === 0 && !st.error)) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const pct = Number(st.percent || 0).toFixed(1);
    $("expProgressBar").style.width = `${pct}%`;
    $("expProgressDetail").textContent = `${st.done} / ${st.total} (${pct}%) · ${st.elapsed_sec}s`;
    $("expProgressText").textContent = st.error
      ? `导出失败: ${st.error}`
      : st.running
      ? `响度对齐与写入中: ${st.current_file || "..."}`
      : "导出完成";
  }

  function renderExportFinished(sum) {
    state.lastExportDir = sum.export_dir || "";
    $("exportResultCard").classList.remove("hidden");
    $("expOutDir").textContent = sum.export_dir;
    $("expOutStats").textContent = `训练切片 ${sum.train_summary.count} 条（${sum.train_summary.total_duration_min} 分钟）｜推荐采样率：${sum.recommended_sample_rate.recommended}`;
    const logsEl = $("expOutLogs");
    if (sum.processing_logs && sum.processing_logs.length) {
      logsEl.classList.remove("hidden");
      logsEl.innerHTML =
        `<strong>处理日志 (${sum.processing_logs.length})：</strong><br>` +
        sum.processing_logs.map(escapeHtml).join("<br>");
    } else {
      logsEl.classList.add("hidden");
    }
  }

  async function executeExport() {
    if (!state.activeTaskId) return;
    const btn = $("btnRunExport");
    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "导出处理中...";
    stopExportPolling();
    const taskId = state.activeTaskId;
    try {
      const startRes = await api(`/api/tasks/${encodeURIComponent(taskId)}/export/start`, {
        method: "POST",
        body: JSON.stringify({ config: readExportConfig() }),
      });
      if (state.activeTaskId !== taskId) {
        btn.disabled = false;
        btn.innerHTML = origHtml;
        return;
      }
      renderExportProgress(startRes.export);
      let errCount = 0;
      const poll = async () => {
        if (state.activeTaskId !== taskId) {
          btn.disabled = false;
          btn.innerHTML = origHtml;
          return;
        }
        try {
          const stRes = await api(`/api/tasks/${encodeURIComponent(taskId)}/export/status`);
          if (state.activeTaskId !== taskId) {
            btn.disabled = false;
            btn.innerHTML = origHtml;
            return;
          }
          errCount = 0;
          const exp = stRes.export;
          renderExportProgress(exp);
          if (!exp.running) {
            stopExportPolling();
            btn.disabled = false;
            btn.innerHTML = origHtml;
            if (exp.error) {
              toast(`导出失败: ${exp.error}`, "error", 5000);
            } else if (exp.summary) {
              renderExportFinished(exp.summary);
              toast("数据集组装导出完成！", "good", 4500);
              await refreshExportHistory();
            }
            return;
          }
        } catch (err) {
          errCount += 1;
          if (errCount >= 3) {
            stopExportPolling();
            btn.disabled = false;
            btn.innerHTML = origHtml;
            toast(`查询导出状态失败: ${err.message}`, "error", 4500);
            return;
          }
        }
        if (state.activeTaskId === taskId) {
          state.exportPollTimer = setTimeout(poll, 300);
        }
      };
      state.exportPollTimer = setTimeout(poll, 300);
    } catch (err) {
      btn.disabled = false;
      btn.innerHTML = origHtml;
      toast(`导出失败: ${err.message}`, "error", 5000);
    }
  }

  async function refreshExportHistory() {
    if (!state.activeTaskId) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/exports`);
      const list = res.exports || [];
      $("expHistoryCount").textContent = `${list.length} 次`;
      if (!list.length) {
        $("expHistoryList").innerHTML = `<div class="hint-text">尚无导出记录</div>`;
        return;
      }
      $("expHistoryList").innerHTML = list
        .map((s) => {
          const ts = s.train_summary || {};
          const rec = s.recommended_sample_rate || {};
          const dirEsc = escapeHtml(s.export_dir || "");
          return `
            <div class="history-item">
              <div class="history-head">
                <strong>${escapeHtml(s.exported_at || "")}</strong>
                <div class="header-right-cluster">
                  <span class="badge badge-info">${escapeHtml(rec.recommended || "")}</span>
                  <button class="btn btn-ghost btn-xs btn-open-history-dir" data-dir="${dirEsc}" type="button" title="在资源管理器中打开本次导出目录"><svg class="ico ico-xs"><use href="#ico-external"/></svg>打开</button>
                </div>
              </div>
              <div class="mono" style="font-size:11px;color:var(--text-muted);word-break:break-all">${dirEsc}</div>
              <div style="margin-top:4px">训练 ${ts.count || 0} 条 (${ts.total_duration_min || 0}m)</div>
            </div>
          `;
        })
        .join("");
    } catch (_) {}
  }

  // ==================== Tab Switching ====================

  async function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });

    if (tabName === "stems") {
      $("emptyState").classList.add("hidden");
      $("workspace").classList.remove("hidden");
      setFocusMode(false);
      stopClipAudio();
      stopAnchorAudio();
      await refreshStemSessions();
      return;
    }

    if (tabName === "packer") {
      $("emptyState").classList.add("hidden");
      $("workspace").classList.remove("hidden");
      setFocusMode(false);
      stopClipAudio();
      stopAnchorAudio();
      const stemPlayer = $("stemAudioPlayer");
      if (stemPlayer && !stemPlayer.paused) stemPlayer.pause();
      if (window.AudioPacker && typeof window.AudioPacker.onTabActivate === "function") {
        await window.AudioPacker.onTabActivate();
      }
      return;
    }

    const stemPlayer = $("stemAudioPlayer");
    if (stemPlayer && !stemPlayer.paused) stemPlayer.pause();

    if (!state.tasks.length) {
      $("workspace").classList.add("hidden");
      $("emptyState").classList.remove("hidden");
      return;
    }

    $("emptyState").classList.add("hidden");
    $("workspace").classList.remove("hidden");

    if (tabName !== "review") {
      setFocusMode(false);
      stopClipAudio();
      stopAnchorAudio();
    } else {
      requestAnimationFrame(() => drawWaveform());
    }

    if (tabName === "dashboard" && state.activeTaskId) {
      const reqTaskId = state.activeTaskId;
      try {
        const data = await api(`/api/tasks/${encodeURIComponent(reqTaskId)}`);
        if (state.activeTaskId !== reqTaskId) return;
        state.stats = data.stats;
        renderDashboard(state.stats);
      } catch (err) {
        toast(`刷新看板数据失败: ${err.message}`, "error");
      }
    } else if (tabName === "export" && state.activeTaskId) {
      await refreshExportPreview();
      await refreshExportHistory();
    }
  }

  // ==================== Global Keyboard Shortcuts ====================

  function isEditableElement(el) {
    if (!el) return false;
    const tag = (el.tagName || "").toUpperCase();
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
  }

  document.addEventListener("keydown", (e) => {
    if (!$("confirmModal").classList.contains("hidden")) {
      if (e.key === "Escape") {
        e.preventDefault();
        resolveStudioConfirm(false);
      } else if (e.key === "Enter") {
        e.preventDefault();
        resolveStudioConfirm(true);
      }
      return;
    }
    if (!$("helpModal").classList.contains("hidden")) {
      if (e.key === "Escape") closeHelpModal();
      return;
    }
    if (!$("settingsModal").classList.contains("hidden")) {
      if (e.key === "Escape") closeSettingsModal();
      return;
    }
    if (!$("aiBatchModal").classList.contains("hidden")) {
      if (e.key === "Escape") $("aiBatchModal").classList.add("hidden");
      return;
    }
    if (!$("cleanStemExportModal").classList.contains("hidden")) {
      if (e.key === "Escape") $("cleanStemExportModal").classList.add("hidden");
      return;
    }
    if (!$("createTaskModal").classList.contains("hidden")) {
      if (e.key === "Escape") closeCreateModal();
      return;
    }
    if (state.activeTab !== "review") return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isEditableElement(document.activeElement)) return;

    const code = e.code;
    const key = e.key.toLowerCase();

    if (code === "Space" || e.key === " ") {
      e.preventDefault();
      if (document.activeElement && document.activeElement.tagName === "BUTTON") {
        document.activeElement.blur();
      }
      toggleClipPlayPause();
      return;
    }

    const is1 = (!e.shiftKey && (key === "1" || code === "Digit1")) || code === "Numpad1";
    const is2 = (!e.shiftKey && (key === "2" || code === "Digit2")) || code === "Numpad2";
    const is3 = (!e.shiftKey && (key === "3" || code === "Digit3")) || code === "Numpad3";
    const is4 = (!e.shiftKey && (key === "4" || code === "Digit4")) || code === "Numpad4" || key === "d";

    if (is1) {
      e.preventDefault();
      applyLabelToCurrent("A_主力", true);
    } else if (is2) {
      e.preventDefault();
      applyLabelToCurrent("B_备选", true);
    } else if (is3) {
      e.preventDefault();
      applyLabelToCurrent("C_干净高音", true);
    } else if (is4) {
      e.preventDefault();
      applyLabelToCurrent("Trash_淘汰", true);
    } else if (key === "q" || code === "KeyQ") {
      e.preventDefault();
      handleSpaceAnchorToggle();
    } else if (key === "g" || code === "KeyG") {
      e.preventDefault();
      adviseCurrentClipWithAi();
    } else if (key === "r") {
      e.preventDefault();
      replayCurrentClip();
    } else if (key === "s" || code === "KeyS") {
      e.preventDefault();
      const order = ["dual", "spec", "wave"];
      const next = order[(order.indexOf(state.waveViewMode || "dual") + 1) % order.length];
      setWaveViewMode(next);
    } else if (key === "z") {
      e.preventDefault();
      undoLastLabel();
    } else if (key === "f") {
      e.preventDefault();
      toggleFocusMode();
    } else if (e.key === "Escape" && state.focusMode) {
      e.preventDefault();
      setFocusMode(false);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (state.currentIndex > 0) {
        selectQueueIndex(state.currentIndex - 1, true);
      }
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (state.currentIndex + 1 < state.queue.length) {
        selectQueueIndex(state.currentIndex + 1, true);
      }
    }
  });

  // ==================== Modal Controls ====================

  function openCreateModal() {
    $("newTaskName").value = "";
    $("newTaskId").value = "";
    $("newTaskSourceDir").value = "";
    $("newTaskCsv").value = "";
    $("createTaskModal").classList.remove("hidden");
    $("newTaskName").focus();
  }

  function closeCreateModal() {
    $("createTaskModal").classList.add("hidden");
  }

  function openHelpModal(scrollToId = "") {
    $("helpModal").classList.remove("hidden");
    const targetId = typeof scrollToId === "string" ? scrollToId : "";
    requestAnimationFrame(() => {
      const body = $("helpModal")?.querySelector(".help-body");
      if (targetId && $(targetId)) {
        $(targetId).scrollIntoView({ behavior: "smooth", block: "start" });
      } else if (body) {
        body.scrollTop = 0;
      }
    });
  }

  function closeHelpModal() {
    $("helpModal").classList.add("hidden");
  }

  async function submitCreateTask() {
    const payload = {
      name: $("newTaskName").value.trim(),
      task_id: $("newTaskId").value.trim(),
      source_dir: $("newTaskSourceDir").value.trim(),
      external_csv: $("newTaskCsv").value.trim(),
    };
    try {
      const res = await api("/api/tasks", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      closeCreateModal();
      toast(`已创建任务「${res.task.name}」`, "good");
      await refreshTasks(res.task.task_id);
      await switchTab("dashboard");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  }

  // ==================== Event Bindings ====================

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("taskSelect").addEventListener("change", (e) => {
    if (e.target.value) loadTask(e.target.value);
  });

  $("btnNewTask").addEventListener("click", openCreateModal);
  $("btnEmptyCreate").addEventListener("click", openCreateModal);
  $("btnEmptyGoStems").addEventListener("click", () => switchTab("stems"));
  if ($("btnEmptyGoPacker")) {
    $("btnEmptyGoPacker").addEventListener("click", () => switchTab("packer"));
  }
  $("btnCloseModal").addEventListener("click", closeCreateModal);
  $("btnCancelModal").addEventListener("click", closeCreateModal);
  $("btnConfirmCreate").addEventListener("click", submitCreateTask);

  $("btnDeleteTask").addEventListener("click", async () => {
    if (!state.activeTaskId || !state.taskData) return;
    const ok = await studioConfirm({
      title: `删除任务记录「${state.taskData.name}」`,
      message: `确认删除任务「${state.taskData.name} (${state.activeTaskId})」的管理记录吗？`,
      sub: `安全提示：仅删除 projects/${state.activeTaskId}/ 下的 manifest.json，绝不会删除或修改任何原始 WAV 音频。`,
      okText: "确认删除记录",
      danger: true,
    });
    if (!ok) return;
    try {
      await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}`, { method: "DELETE" });
      toast("任务记录已删除（源 WAV 未受影响）", "good");
      await refreshTasks();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // Dashboard actions
  $("btnScanIncremental").addEventListener("click", () => triggerScan("incremental"));
  $("btnScanReverbOnly").addEventListener("click", () => triggerScan("reverb_only"));
  $("btnScanFull").addEventListener("click", () => triggerScan("full"));

  // DAW Waveform / Spectrogram View Mode, Ceiling & Palette Switchers
  $("dawViewPills").addEventListener("click", (e) => {
    const btn = e.target.closest(".daw-view-btn");
    if (!btn) return;
    btn.blur();
    setWaveViewMode(btn.dataset.wview);
  });
  $("dawSpecMaxPills").addEventListener("click", (e) => {
    const btn = e.target.closest(".daw-specmax-btn");
    if (!btn) return;
    btn.blur();
    setSpecMaxHz(Number(btn.dataset.fmax));
  });
  $("btnSpecPalette").addEventListener("click", () => {
    $("btnSpecPalette").blur();
    state.specPalette = state.specPalette === "magma" ? "ice" : "magma";
    localStorage.setItem("audio_studio_spec_pal", state.specPalette);
    syncWaveViewControls();
    drawWaveform();
  });

  // External Local Acoustic Scorer UI Wiring
  $("extCfgMode").addEventListener("change", syncExtModeFields);
  $("btnExtFillExample").addEventListener("click", () => {
    $("extCfgMode").value = "cli_script";
    $("extCfgName").value = "示例模板 (DSP代理)";
    $("extCfgCommand").value = "python scorers/example_scorer.py";
    syncExtModeFields();
    toast("已填入开箱示例模板命令，可直接点击「测试插件接口」验证", "info");
  });
  $("btnSaveExtCfg").addEventListener("click", async () => {
    try {
      const res = await api("/api/external_scorer/config", {
        method: "PUT",
        body: JSON.stringify(readExternalScorerForm()),
      });
      state.extScorerConfig = res.config;
      updateDashExtScorerBadge();
      toast("外部声学打分插件配置已保存", "good");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });
  $("btnTestExtCfg").addEventListener("click", async () => {
    const box = $("extCfgTestResult");
    box.classList.remove("hidden");
    box.textContent = "正在调用外部打分插件进行连通性测试...";
    try {
      const payload = { ...readExternalScorerForm(), task_id: state.activeTaskId || undefined };
      const res = await api("/api/external_scorer/test", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const sampleStr = res.sample_result ? ` ｜ 样本试跑: ${JSON.stringify(res.sample_result)}` : "";
      box.textContent = `✓ 测试成功 (${res.latency_ms} ms) · 模型 ${res.model} · ${res.message}${sampleStr}`;
    } catch (err) {
      box.textContent = `✕ 测试失败: ${err.message}`;
    }
  });
  $("btnDashOpenExtSettings").addEventListener("click", () => openSettingsModal("extscorer"));
  $("btnDashRunExtScore").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    if (!state.extScorerConfig || state.extScorerConfig.mode === "disabled") {
      toast("请先配置并启用外部打分插件", "warn");
      openSettingsModal("extscorer");
      return;
    }
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/external_score/start`, {
        method: "POST",
        body: JSON.stringify({ filter_mode: "all", only_unscored: true }),
      });
      renderExtScoreStatus(res.job);
      startExtScorePolling();
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });
  $("btnDashStopExtScore").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/external_score/stop`, {
        method: "POST",
      });
      renderExtScoreStatus(res.job);
      toast("已请求停止外部打分", "info");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("btnSaveCsv").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}`, {
        method: "PUT",
        body: JSON.stringify({ external_csv: $("dashCsvInput").value.trim() }),
      });
      state.stats = res.stats;
      renderDashboard(state.stats);
      toast("外部 manifest.csv 已更新并完成 PC 关联重算", "good");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("btnRecalc").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/recalculate`, {
        method: "POST",
        body: JSON.stringify({ thresholds: readThresholdInputs() }),
      });
      state.stats = res.stats;
      populateThresholds(res.thresholds);
      renderDashboard(state.stats);
      await loadReviewQueue($("revGroupSelect").value, "", false);
      toast("已按新阈值完成纯内存秒级重算分流", "good");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  $("thHighF0Mode").addEventListener("change", syncHighF0ModeUI);
  $("thEnableHfTriage").addEventListener("change", syncHfTriageUI);
  $("thMinHfPreset").addEventListener("change", () => {
    const v = $("thMinHfPreset").value;
    if (v === "custom") {
      $("thMinHf").focus();
      $("thMinHf").select();
    } else {
      $("thMinHf").value = v;
    }
  });
  $("thMaxHfPreset").addEventListener("change", () => {
    const v = $("thMaxHfPreset").value;
    if (v === "custom") {
      $("thMaxHf").focus();
      $("thMaxHf").select();
    } else {
      $("thMaxHf").value = v;
    }
  });
  $("thMinHf").addEventListener("input", () => syncHfPresetFromInput("thMinHfPreset", "thMinHf"));
  $("thMaxHf").addEventListener("input", () => syncHfPresetFromInput("thMaxHfPreset", "thMaxHf"));

  $("btnResetThresholds").addEventListener("click", () => {
    populateThresholds(DEFAULT_THRESHOLDS);
    $("btnRecalc").click();
  });

  // Song group search & filter pills on Dashboard
  $("dashGroupSearch").addEventListener("input", (e) => {
    state.groupSearchText = e.target.value;
    renderSongGroupTable();
  });

  $("dashGroupFilterTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".pill-tab");
    if (!tab) return;
    state.groupFilterMode = tab.dataset.gfilter || "all";
    $("dashGroupFilterTabs").querySelectorAll(".pill-tab").forEach((t) => {
      t.classList.toggle("active", t === tab);
    });
    renderSongGroupTable();
  });

  document.querySelectorAll(".kpi-card.clickable").forEach((card) => {
    card.addEventListener("click", async () => {
      const filter = card.dataset.jumpFilter;
      $("revFilterSelect").value = filter;
      $("revGroupSelect").value = "";
      await switchTab("review");
      await loadReviewQueue("", "", false);
    });
  });

  $("groupBlacklistSummary").addEventListener("click", () => {
    state.groupFilterMode = "blacklisted";
    $("dashGroupFilterTabs").querySelectorAll(".pill-tab").forEach((t) => {
      t.classList.toggle("active", t.dataset.gfilter === "blacklisted");
    });
    renderSongGroupTable();
  });

  $("groupTableBody").addEventListener("click", async (e) => {
    const jumpBtn = e.target.closest(".btn-jump-group");
    if (jumpBtn) {
      const group = jumpBtn.dataset.group;
      $("revFilterSelect").value = "all";
      $("revSortSelect").value = "song_group";
      await switchTab("review");
      await loadReviewQueue(group, "", false);
      return;
    }
    const restoreBtn = e.target.closest(".btn-restore-group-row");
    if (restoreBtn) {
      await restoreSongGroupTrash(restoreBtn.dataset.group);
      return;
    }
    const trashBtn = e.target.closest(".btn-trash-group-row");
    if (trashBtn) {
      await batchTrashSongGroup(trashBtn.dataset.group);
    }
  });

  $("btnRevEmptyShowGroupAll").addEventListener("click", () => {
    $("revFilterSelect").value = "all";
    loadReviewQueue(null, "", false);
  });
  $("btnRevEmptyRestoreGroup").addEventListener("click", () => {
    const grp = $("revGroupSelect").value;
    if (grp) restoreSongGroupTrash(grp);
  });

  function stepSongGroup(delta) {
    const groups = (state.stats && state.stats.song_groups) || [];
    if (!groups.length) return;
    const names = groups.map((g) => g.song_group);
    const curSel = $("revGroupSelect").value;
    if (curSel) {
      const curIdx = names.indexOf(curSel);
      const nextIdx =
        curIdx < 0
          ? 0
          : (curIdx + delta + names.length) % names.length;
      loadReviewQueue(names[nextIdx], "", $("chkAutoPlay").checked);
      return;
    }
    // If viewing all groups, jump to the first clip of prev/next group in current queue (or filter to next group)
    const curClipGroup =
      state.currentIndex >= 0 && state.queue[state.currentIndex]
        ? state.queue[state.currentIndex].song_group
        : "";
    const curIdx = names.indexOf(curClipGroup);
    const targetIdx =
      curIdx < 0
        ? delta > 0
          ? 0
          : names.length - 1
        : (curIdx + delta + names.length) % names.length;
    const targetGroup = names[targetIdx];
    const qIdx = state.queue.findIndex((it) => it.song_group === targetGroup);
    if (qIdx >= 0) {
      selectQueueIndex(qIdx, $("chkAutoPlay").checked);
    } else {
      loadReviewQueue(targetGroup, "", $("chkAutoPlay").checked);
    }
  }

  // Review actions
  $("revFilterSelect").addEventListener("change", () => loadReviewQueue(null, "", false));
  $("revSortSelect").addEventListener("change", () => loadReviewQueue(null, "", false));
  $("revGroupSelect").addEventListener("change", () => loadReviewQueue(null, "", false));
  $("btnPrevGroup").addEventListener("click", () => {
    $("btnPrevGroup").blur();
    stepSongGroup(-1);
  });
  $("btnNextGroup").addEventListener("click", () => {
    $("btnNextGroup").blur();
    stepSongGroup(1);
  });

  let searchDebounce = null;
  $("revSearchInput").addEventListener("input", () => {
    if (searchDebounce) clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => loadReviewQueue(null, "", false), 250);
  });

  $("btnTrashGroup").addEventListener("click", () => {
    const selected = $("revGroupSelect").value;
    const currentClipGroup =
      state.currentIndex >= 0 && state.queue[state.currentIndex]
        ? state.queue[state.currentIndex].song_group
        : "";
    batchTrashSongGroup(selected || currentClipGroup);
  });

  $("btnFocusMode").addEventListener("click", () => {
    $("btnFocusMode").blur();
    toggleFocusMode();
  });
  $("btnExitFocus").addEventListener("click", () => setFocusMode(false));
  $("btnFocusPlayAnchor").addEventListener("click", () => {
    $("btnFocusPlayAnchor").blur();
    handleSpaceAnchorToggle();
  });

  $("queueList").addEventListener("click", (e) => {
    const hdr = e.target.closest(".queue-group-header");
    if (hdr && hdr.dataset.group) {
      loadReviewQueue(hdr.dataset.group, "", false);
      return;
    }
    const row = e.target.closest(".queue-item");
    if (!row) return;
    const idx = Number(row.dataset.qidx);
    if (!Number.isNaN(idx)) {
      selectQueueIndex(idx, true);
    }
  });

  document.querySelectorAll(".label-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.blur();
      applyLabelToCurrent(btn.dataset.label, true);
    });
  });

  $("btnPlayPause").addEventListener("click", () => {
    $("btnPlayPause").blur();
    toggleClipPlayPause();
  });
  $("btnReplay").addEventListener("click", () => {
    $("btnReplay").blur();
    replayCurrentClip();
  });
  $("btnToggleAnchor").addEventListener("click", () => {
    $("btnToggleAnchor").blur();
    handleSpaceAnchorToggle();
  });
  $("btnUndo").addEventListener("click", () => {
    $("btnUndo").blur();
    undoLastLabel();
  });
  $("btnPrev").addEventListener("click", () => {
    $("btnPrev").blur();
    if (state.currentIndex > 0) selectQueueIndex(state.currentIndex - 1, true);
  });
  $("btnNext").addEventListener("click", () => {
    $("btnNext").blur();
    if (state.currentIndex + 1 < state.queue.length) selectQueueIndex(state.currentIndex + 1, true);
  });
  $("btnClearLabel").addEventListener("click", () => {
    $("btnClearLabel").blur();
    applyLabelToCurrent(null, false);
  });

  // Playback speed & volume
  $("speedPills").addEventListener("click", (e) => {
    const btn = e.target.closest(".speed-btn");
    if (!btn) return;
    btn.blur();
    state.playbackRate = Number(btn.dataset.rate) || 1.0;
    localStorage.setItem("audio_studio_rate", String(state.playbackRate));
    applyAudioSettings();
  });

  $("volSlider").addEventListener("input", (e) => {
    state.volume = Number(e.target.value);
    localStorage.setItem("audio_studio_vol", String(state.volume));
    applyAudioSettings();
  });

  // Anchors
  $("btnSaveAnchors").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/anchors`, {
        method: "PUT",
        body: JSON.stringify({
          anchors: [$("anchorInput0").value.trim(), $("anchorInput1").value.trim()],
        }),
      });
      state.anchors = res.anchors || [];
      $("anchorInput0").value = state.anchors[0] || "";
      $("anchorInput1").value = state.anchors[1] || "";
      state.activeAnchorIdx = 0;
      updateAnchorBadge();
      toast(`已保存 ${state.anchors.length} 条标准参考音，盲审时可随时按 Q 对比试听`, "good");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });

  async function setCurrentAsAnchor(slot) {
    if (!state.activeTaskId || state.currentIndex < 0) return;
    const item = state.queue[state.currentIndex];
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/anchors/from_clip`, {
        method: "POST",
        body: JSON.stringify({ slot, rel_path: item.rel_path }),
      });
      state.anchors = res.anchors || [];
      $("anchorInput0").value = state.anchors[0] || "";
      $("anchorInput1").value = state.anchors[1] || "";
      updateAnchorBadge();
      toast(`已将「${item.filename}」存为标准参考音 #${slot + 1}（按 Q 可随时对比听）`, "good");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  $("btnSetAnchor0").addEventListener("click", () => setCurrentAsAnchor(0));
  $("btnSetAnchor1").addEventListener("click", () => setCurrentAsAnchor(1));
  $("btnPlayAnchor0").addEventListener("click", () => playAnchor(0, true));
  $("btnPlayAnchor1").addEventListener("click", () => playAnchor(1, true));
  $("btnDriftPlayAnchor").addEventListener("click", () => handleSpaceAnchorToggle());
  $("btnDriftDismiss").addEventListener("click", dismissDriftAlert);

  // Export tab bindings
  $("expEnableMaxDur").addEventListener("change", () => {
    syncExportCapControls();
    scheduleExportPreview();
  });
  $("expEnableHighCap").addEventListener("change", () => {
    syncExportCapControls();
    scheduleExportPreview();
  });
  $("expMaxMinPresets").addEventListener("click", (e) => {
    const btn = e.target.closest(".cap-preset-btn");
    if (!btn) return;
    const v = Number(btn.dataset.val);
    if (v <= 0) {
      $("expEnableMaxDur").checked = false;
    } else {
      $("expEnableMaxDur").checked = true;
      $("expMaxMin").value = String(v);
    }
    syncExportCapControls();
    scheduleExportPreview();
  });
  $("expHighPctPresets").addEventListener("click", (e) => {
    const btn = e.target.closest(".cap-preset-btn");
    if (!btn) return;
    const v = Number(btn.dataset.val);
    if (v <= 0) {
      $("expEnableHighCap").checked = false;
    } else {
      $("expEnableHighCap").checked = true;
      $("expHighPct").value = String(v);
    }
    syncExportCapControls();
    scheduleExportPreview();
  });
  $("expMaxMin").addEventListener("input", syncExportCapControls);
  $("expHighPct").addEventListener("input", syncExportCapControls);

  $("healthCheckList").addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-hc-enable-high-cap");
    if (!btn) return;
    $("expEnableHighCap").checked = true;
    if (!Number($("expHighPct").value) || Number($("expHighPct").value) > 30) {
      $("expHighPct").value = 20;
    }
    syncExportCapControls();
    refreshExportPreview();
    toast("已开启高音占比上限（≤20%）并刷新预览", "good", 2200);
  });

  [
    "expMainPool",
    "expMaxMin",
    "expMinMin",
    "expHighPct",
    "expSpeechDir",
    "expSpeechPct",
    "expBalanced",
    "expLoudnessNorm",
  ].forEach((id) => {
    const el = $(id);
    el.addEventListener("change", scheduleExportPreview);
    if (el.tagName === "INPUT" && el.type !== "checkbox") {
      el.addEventListener("input", scheduleExportPreview);
    }
  });

  $("btnPreviewExport").addEventListener("click", refreshExportPreview);
  $("btnRunExport").addEventListener("click", executeExport);
  $("btnOpenExportDir").addEventListener("click", () => {
    openLocalFolder(state.lastExportDir || $("expOutDir").textContent);
  });
  $("expHistoryList").addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-open-history-dir");
    if (btn && btn.dataset.dir) openLocalFolder(btn.dataset.dir);
  });
  $("btnOpenSourceDir").addEventListener("click", () => {
    openLocalFolder($("dashSourceDir").textContent);
  });

  // Studio Confirm modal bindings
  $("btnCloseConfirm").addEventListener("click", () => resolveStudioConfirm(false));
  $("btnCancelConfirm").addEventListener("click", () => resolveStudioConfirm(false));
  $("btnOkConfirm").addEventListener("click", () => resolveStudioConfirm(true));
  $("confirmModal").addEventListener("click", (e) => {
    if (e.target === $("confirmModal")) resolveStudioConfirm(false);
  });

  // Help modal bindings
  $("btnOpenHelp").addEventListener("click", openHelpModal);
  $("btnCloseHelp").addEventListener("click", closeHelpModal);
  $("btnCloseHelpOk").addEventListener("click", closeHelpModal);
  $("helpModal").addEventListener("click", (e) => {
    if (e.target === $("helpModal")) closeHelpModal();
  });

  // Native Windows folder/file picker bindings
  async function handlePickPathButton(btn) {
    const targetId = btn.dataset.target;
    const inputEl = targetId ? $(targetId) : null;
    if (!inputEl) return;

    const mode = btn.dataset.mode || "directory";
    const fileKind = btn.dataset.kind || "all";
    const title = btn.dataset.title || "";
    const initialDir =
      inputEl.value.trim() ||
      (state.taskData && state.taskData.source_dir ? state.taskData.source_dir : "");

    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "选择中...";
    try {
      const res = await api("/api/pick_path", {
        method: "POST",
        body: JSON.stringify({
          mode,
          file_kind: fileKind,
          title,
          initial_dir: initialDir,
        }),
      });
      if (!res.cancelled && res.path) {
        inputEl.value = res.path;
        inputEl.dispatchEvent(new Event("input", { bubbles: true }));
        inputEl.dispatchEvent(new Event("change", { bubbles: true }));
      }
    } catch (err) {
      toast(err.message, "error", 4000);
    } finally {
      btn.disabled = false;
      btn.innerHTML = origHtml;
      btn.blur();
    }
  }

  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-pick-path");
    if (btn) {
      e.preventDefault();
      handlePickPathButton(btn);
    }
  });

  // Boot
  applyAudioSettings();
  syncExportCapControls();
  syncUiPrefsToControls();

  $("chkAutoPlay").addEventListener("change", () => {
    state.autoPlayNext = $("chkAutoPlay").checked;
    localStorage.setItem("audio_studio_auto_play", state.autoPlayNext ? "1" : "0");
    if ($("prefAutoPlay")) $("prefAutoPlay").checked = state.autoPlayNext;
  });

  // Settings modal & AI Config bindings
  $("btnOpenSettings").addEventListener("click", () => openSettingsModal("ai"));
  $("btnToggleAnchorInputs").addEventListener("click", () => {
    const wrap = $("anchorInputsWrap");
    const isHidden = wrap.classList.toggle("hidden");
    $("btnToggleAnchorInputs").textContent = isHidden ? "路径 ▾" : "收起 ▴";
  });
  $("dashSourceDir").addEventListener("click", () => {
    const txt = $("dashSourceDir").textContent.trim();
    if (!txt) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(() => toast("已复制源切片目录路径", "good", 1800)).catch(() => {});
    }
  });
  $("btnCloseSettings").addEventListener("click", () => closeSettingsModal(true));
  $("btnCancelSettings").addEventListener("click", () => closeSettingsModal(true));
  $("settingsModal").addEventListener("click", (e) => {
    if (e.target === $("settingsModal")) closeSettingsModal(true);
  });
  document.querySelectorAll(".settings-tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => switchSettingsTab(tabBtn.dataset.stab || "ai"));
  });

  // Topbar Quick Light/Dark Toggle
  $("btnQuickTheme").addEventListener("click", async () => {
    const nextTheme = state.uiPrefsSaved.theme === "light" ? (state.lastDarkTheme || "dark") : "light";
    const next = { ...state.uiPrefsSaved, theme: nextTheme };
    applyUiPrefsToDom(next, true);
    state.uiPrefsSaved = { ...next };
    syncAppearanceControls(next);
    try {
      await api("/api/ui/prefs", { method: "PUT", body: JSON.stringify({ theme: nextTheme }) });
    } catch (_) {}
  });

  // Appearance Tab Live Preview & Persistence
  function previewAppearanceLive() {
    const form = readAppearanceForm();
    syncAppearanceControls(form);
    applyUiPrefsToDom(form, false);
  }

  $("themeCardGrid").addEventListener("click", (e) => {
    const card = e.target.closest(".theme-card");
    if (!card) return;
    document.querySelectorAll(".theme-card").forEach((c) => c.classList.toggle("active", c === card));
    previewAppearanceLive();
  });

  ["uiBgOverlay", "uiCardOpacity", "uiGlassBlur"].forEach((id) => {
    $(id).addEventListener("input", previewAppearanceLive);
  });
  $("uiBgFit").addEventListener("change", previewAppearanceLive);
  $("uiBgPath").addEventListener("change", previewAppearanceLive);
  $("btnClearBgImage").addEventListener("click", () => {
    $("uiBgPath").value = "";
    previewAppearanceLive();
  });

  $("btnResetAppearance").addEventListener("click", () => {
    syncAppearanceControls(DEFAULT_UI_PREFS);
    applyUiPrefsToDom(DEFAULT_UI_PREFS, false);
    toast("已预览默认深邃黑外观，点「保存外观设置」写入本地", "info", 2200);
  });

  $("btnSaveAppearance").addEventListener("click", async () => {
    const payload = readAppearanceForm();
    try {
      const res = await api("/api/ui/prefs", {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      const saved = normalizeUiPrefsClient(res.prefs || payload);
      state.uiPrefsSaved = saved;
      applyUiPrefsToDom(saved, true);
      syncAppearanceControls(saved);
      closeSettingsModal(false);
      toast("外观主题与背景设置已保存", "good");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });

  $("btnSavePrefs").addEventListener("click", () => {
    const every = Number($("prefDriftEvery").value);
    const prefetch = Number($("prefWavePrefetch").value);
    const autoPlay = $("prefAutoPlay").checked;
    state.driftRemindEvery = Number.isFinite(every) ? every : 25;
    state.waveformPrefetchCount = Number.isFinite(prefetch) ? Math.max(0, Math.min(6, prefetch)) : 3;
    state.autoPlayNext = autoPlay;
    localStorage.setItem("audio_studio_drift_every", String(state.driftRemindEvery));
    localStorage.setItem("audio_studio_prefetch_n", String(state.waveformPrefetchCount));
    localStorage.setItem("audio_studio_auto_play", autoPlay ? "1" : "0");
    syncUiPrefsToControls();
    closeSettingsModal();
    toast("盲审与交互偏好已保存", "good");
  });
  $("btnResetPrefs").addEventListener("click", () => {
    state.driftRemindEvery = 25;
    state.waveformPrefetchCount = 3;
    state.autoPlayNext = true;
    localStorage.setItem("audio_studio_drift_every", "25");
    localStorage.setItem("audio_studio_prefetch_n", "3");
    localStorage.setItem("audio_studio_auto_play", "1");
    syncUiPrefsToControls();
    toast("已恢复默认偏好设置", "info");
  });
  $("btnRefreshEnv").addEventListener("click", loadEnvInfo);
  $("btnJumpThresholds").addEventListener("click", async () => {
    closeSettingsModal();
    await switchTab("dashboard");
    const det = $("dashThresholdDetails");
    if (det) det.open = true;
    const card = $("dashThresholdDetails") || $("dashThresholdCard");
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.remove("flash-highlight");
      void card.offsetWidth;
      card.classList.add("flash-highlight");
    }
  });

  $("aiCfgProtocol").addEventListener("change", () => {
    const p = $("aiCfgProtocol").value;
    const curUrl = $("aiCfgBaseUrl").value.trim();
    const isGoogle = p === "gemini_decisions" || p === "gemini_native";
    if (!curUrl || curUrl === "https://generativelanguage.googleapis.com" || curUrl === "https://api.openai.com/v1") {
      $("aiCfgBaseUrl").value = isGoogle ? "https://generativelanguage.googleapis.com" : "https://api.openai.com/v1";
    }
    $("aiCfgReverbThreshWrap").classList.toggle("hidden", p !== "gemini_decisions");
    updateAiEndpointPreview();
    loadCachedUpstreamModels();
    if (state.aiModelMode === "upstream") renderUpstreamModelList();
  });
  $("aiCfgReverbThresh").addEventListener("input", () => {
    $("aiCfgReverbThreshVal").textContent = `${$("aiCfgReverbThresh").value}%`;
  });
  $("btnQuotaFreePreset").addEventListener("click", () => {
    $("aiCfgRpmLimit").value = "200";
    $("aiCfgTpmLimit").value = "50000";
    $("aiCfgRpdLimit").value = "10000";
    toast("已填入 Google AI Studio 免费层限额 (200 RPM / 50K TPM / 10K RPD)", "info");
  });
  $("btnQuotaUnlimitedPreset").addEventListener("click", () => {
    $("aiCfgRpmLimit").value = "0";
    $("aiCfgTpmLimit").value = "0";
    $("aiCfgRpdLimit").value = "0";
    toast("已设为不限速 (0)，请保存生效", "info");
  });
  $("btnResetDailyQuota").addEventListener("click", async () => {
    try {
      const res = await api("/api/ai/quota/reset_daily", { method: "POST" });
      state.aiQuota = res.quota || null;
      renderQuotaTodayText(state.aiQuota);
      toast("本机今日用量计数已清零", "good");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("aiCfgBaseUrl").addEventListener("input", updateAiEndpointPreview);
  $("aiCfgBaseUrl").addEventListener("change", () => {
    updateAiEndpointPreview();
    loadCachedUpstreamModels();
    if (state.aiModelMode === "upstream") renderUpstreamModelList();
  });
  $("btnResetAiUrl").addEventListener("click", () => {
    const p = $("aiCfgProtocol").value;
    $("aiCfgBaseUrl").value =
      p === "gemini_decisions" || p === "gemini_native"
        ? "https://generativelanguage.googleapis.com"
        : "https://api.openai.com/v1";
    updateAiEndpointPreview();
    loadCachedUpstreamModels();
    if (state.aiModelMode === "upstream") renderUpstreamModelList();
  });
  $("btnFillLocalSocks").addEventListener("click", () => {
    $("aiCfgProxyUrl").value = "socks5h://127.0.0.1:10808";
  });

  // Dual-mode model selector bindings
  $("aiModelModeTabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill-tab");
    if (!btn) return;
    setAiModelMode(btn.dataset.mmode || "manual");
  });
  $("aiCfgModel").addEventListener("input", () => {
    syncSelectedModelBadge();
    if (state.aiModelMode === "upstream") renderUpstreamModelList();
  });
  $("aiModelSearch").addEventListener("input", renderUpstreamModelList);
  $("aiUpstreamList").addEventListener("click", (e) => {
    const row = e.target.closest(".model-upstream-item");
    if (!row || !row.dataset.modelId) return;
    $("aiCfgModel").value = row.dataset.modelId;
    syncSelectedModelBadge();
    renderUpstreamModelList();
  });

  $("btnFetchAiModels").addEventListener("click", async () => {
    const btn = $("btnFetchAiModels");
    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "GET 拉取中...";
    try {
      const res = await api("/api/ai/models", {
        method: "POST",
        body: JSON.stringify(readAiConfigForm(true)),
      });
      const models = res.models || [];
      state.upstreamModels = models;
      state.upstreamEndpoint = res.endpoint || "";
      saveCachedUpstreamModels(models, state.upstreamEndpoint);
      setAiModelMode("upstream");
      renderUpstreamModelList();
      if (!models.length) {
        toast("上游 GET /models 返回空列表，可切回「手动输入」直接填写模型 ID", "warn");
      } else {
        toast(`已从上游 GET 获取 ${models.length} 个模型`, "good");
      }
    } catch (err) {
      toast(err.message, "error", 4500);
    } finally {
      btn.disabled = false;
      btn.innerHTML = origHtml;
    }
  });

  $("btnTestAiCfg").addEventListener("click", async () => {
    const box = $("aiCfgTestResult");
    box.classList.remove("hidden", "status-good");
    box.textContent = "正在连接并验证模型响应...";
    try {
      const res = await api("/api/ai/test", {
        method: "POST",
        body: JSON.stringify(readAiConfigForm(true)),
      });
      box.classList.add("status-good");
      const outTokInfo =
        res.protocol === "gemini_decisions"
          ? ` · 0输出Token (ready=${Number(res.noul ?? 0).toFixed(2)})`
          : "";
      box.textContent = `✓ 连接成功！模型: ${res.model}${outTokInfo} · 耗时: ${res.latency_ms} ms`;
    } catch (err) {
      box.classList.remove("status-good");
      box.textContent = `✕ 测试失败: ${err.message}`;
    }
  });

  $("btnSaveAiCfg").addEventListener("click", async () => {
    try {
      const payload = readAiConfigForm(true);
      await api("/api/ai/config", { method: "PUT", body: JSON.stringify(payload) });
      await refreshAiConfig();
      closeSettingsModal();
      toast("Gemini 配置已保存", "good");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });

  $("btnAiAdviseClip").addEventListener("click", () => {
    $("btnAiAdviseClip").blur();
    adviseCurrentClipWithAi();
  });
  $("btnReaskAiClip").addEventListener("click", () => {
    $("btnReaskAiClip").blur();
    adviseCurrentClipWithAi();
  });
  $("btnOpenAiScoreHelp").addEventListener("click", () => {
    $("btnOpenAiScoreHelp").blur();
    openHelpModal("helpSectionScores");
  });
  $("btnAcceptAiLabel").addEventListener("click", () => {
    $("btnAcceptAiLabel").blur();
    const it = state.currentIndex >= 0 ? state.queue[state.currentIndex] : null;
    const sug = it && it.ai_analysis && it.ai_analysis.suggested_label;
    if (sug) applyLabelToCurrent(sug, true);
  });

  // Batch AI modal bindings (percentage-driven with live real-time slice count preview)
  let _aiBatchPreviewTimer = null;
  function readAiBatchPayload() {
    return {
      mode: $("aiBatchMode").value,
      filter_mode: $("aiBatchFilter").value,
      song_group: $("aiBatchGroup").value.trim(),
      sample_percent: Math.max(1, Math.min(100, Number($("aiBatchPercent").value) || 20)),
      concurrency: Number($("aiBatchConcurrency").value) || 3,
      skip_analyzed: $("aiBatchSkipDone").checked,
    };
  }
  function syncAiBatchPctUi(pct) {
    const val = Math.max(1, Math.min(100, Math.round(Number(pct) || 20)));
    $("aiBatchPercent").value = String(val);
    $("aiBatchPercentVal").textContent = val >= 100 ? "100%（全量）" : `${val}%`;
    document.querySelectorAll("#aiBatchPctPresets .pct-preset-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.pct) === val);
    });
  }
  async function refreshAiBatchPreview() {
    const box = $("aiBatchPreviewBox");
    if (!box || !state.activeTaskId) return;
    const reqTaskId = state.activeTaskId;
    const seq = ++state.aiBatchPreviewSeq;
    const payload = readAiBatchPayload();
    box.textContent = "正在计算当前范围命中的切片数...";
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(reqTaskId)}/ai/batch/preview`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (seq !== state.aiBatchPreviewSeq || state.activeTaskId !== reqTaskId) return;
      if (!res.matched_total) {
        box.innerHTML = `当前筛选下命中 <strong>0</strong> 条符合条件切片（可关闭「跳过已有」或换个池子）。`;
      } else {
        const modeDesc =
          payload.mode === "sample_per_group" && !payload.song_group
            ? `每首歌按 ${payload.sample_percent}% 均匀抽样（每首至少 1 条）`
            : payload.sample_percent >= 100
              ? "全量 100% 分析"
              : `队列整体按 ${payload.sample_percent}% 均匀抽取`;
        const tokW = res.est_total_tokens ? `${(res.est_total_tokens / 10000).toFixed(1)} 万 Token` : "--";
        const q = res.quota || {};
        const tpmLbl = q.tpm_limit > 0 ? `${Math.round(q.tpm_limit / 1000)}K TPM 控速` : "不限速";
        const rpdInfo =
          q.rpd_limit > 0
            ? `今日 RPD 剩余 ${Number(q.rpd_remaining ?? 0).toLocaleString()} / ${Number(q.rpd_limit).toLocaleString()}`
            : "RPD 不限";
        const warnLine = res.will_exceed_rpd
          ? `<div class="batch-preview-warn">⚠ 本次条数 (${res.selected_count}) 超过今日剩余 RPD (${q.rpd_remaining})，达上限时会自动安全停机保存进度。</div>`
          : "";
        box.innerHTML =
          `<div>当前池命中 <strong>${res.matched_total}</strong> 条（${res.matched_groups} 首）→ ${modeDesc}，将处理 <strong>${res.selected_count}</strong> 条（覆盖 ${res.selected_groups} 首 · 实占 ${res.effective_percent}%）</div>` +
          `<div style="margin-top:3px;color:var(--text-muted)">预估消耗 ~${tokW} · ${tpmLbl}约需 <strong>${res.est_minutes ?? "--"}</strong> 分钟 · ${rpdInfo}</div>` +
          warnLine;
      }
    } catch (_) {
      box.textContent = `按 ${payload.sample_percent}% 比例执行（重启 start.bat 后可实时显示精确命中条数）。`;
    }
  }
  function scheduleAiBatchPreview() {
    clearTimeout(_aiBatchPreviewTimer);
    _aiBatchPreviewTimer = setTimeout(refreshAiBatchPreview, 120);
  }
  function openAiBatchModal() {
    if (!state.activeTaskId) return;
    const curGrp = $("revGroupSelect").value;
    $("aiBatchGroup").value = state.activeTab === "review" && curGrp ? curGrp : "";
    syncAiBatchPctUi($("aiBatchPercent").value || 20);
    $("aiBatchModal").classList.remove("hidden");
    refreshAiBatchPreview();
  }
  $("btnDashOpenAiBatch").addEventListener("click", openAiBatchModal);
  $("btnRevOpenAiBatch").addEventListener("click", openAiBatchModal);
  $("btnDashStopAiBatch").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    try {
      await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/ai/batch/stop`, { method: "POST" });
      toast("已请求停止 Gemini 批量诊断...", "info");
    } catch (err) {
      toast(`请求停止失败: ${err.message}`, "error");
    }
  });
  $("btnCloseAiBatch").addEventListener("click", () => $("aiBatchModal").classList.add("hidden"));
  $("btnCancelAiBatch").addEventListener("click", () => $("aiBatchModal").classList.add("hidden"));
  $("aiBatchMode").addEventListener("change", scheduleAiBatchPreview);
  $("aiBatchFilter").addEventListener("change", scheduleAiBatchPreview);
  $("aiBatchGroup").addEventListener("input", scheduleAiBatchPreview);
  $("aiBatchConcurrency").addEventListener("input", scheduleAiBatchPreview);
  $("aiBatchSkipDone").addEventListener("change", scheduleAiBatchPreview);
  $("aiBatchPercent").addEventListener("input", () => {
    syncAiBatchPctUi($("aiBatchPercent").value);
    scheduleAiBatchPreview();
  });
  $("aiBatchPctPresets").addEventListener("click", (e) => {
    const btn = e.target.closest(".pct-preset-btn");
    if (!btn) return;
    syncAiBatchPctUi(btn.dataset.pct);
    refreshAiBatchPreview();
  });
  $("btnStartAiBatch").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    if (!state.aiConfig || !state.aiConfig.has_api_key) {
      toast("请先配置 Gemini API Key", "warn");
      $("aiBatchModal").classList.add("hidden");
      openAiConfigModal();
      return;
    }
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/ai/batch/start`, {
        method: "POST",
        body: JSON.stringify(readAiBatchPayload()),
      });
      $("aiBatchModal").classList.add("hidden");
      renderAiBatchStatus(res.ai_batch);
      startAiBatchPolling();
      toast(`已启动 Gemini 批量诊断（共 ${res.ai_batch.total} 条）`, "info");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });

  async function applyAiDrafts(onlyLabels) {
    if (!state.activeTaskId) return;
    const isTrashOnly = onlyLabels && onlyLabels.length === 1 && onlyLabels[0] === "Trash_淘汰";
    const ok = await studioConfirm({
      title: isTrashOnly ? "批量淘汰 AI 建议项" : "批量采纳全部 AI 建议",
      message: isTrashOnly
        ? "确认将尚未人工打标、且 Gemini 建议 Trash_淘汰 的切片批量标为淘汰吗？"
        : "确认将尚未人工打标且有 Gemini 建议的切片批量填入 AI 建议标签（A/B/C/淘汰）吗？",
      sub: "绝不会覆盖你已经手动按 1/2/3/4 打标的切片，且 100% 不删原文件。",
      okText: isTrashOnly ? "确认批量淘汰" : "确认采纳草稿",
      danger: isTrashOnly,
    });
    if (!ok) return;
    try {
      const res = await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/ai/apply_drafts`, {
        method: "POST",
        body: JSON.stringify({ only_labels: onlyLabels }),
      });
      state.stats = res.stats;
      renderDashboard(state.stats);
      await loadReviewQueue($("revGroupSelect").value, "", false);
      toast(`已按 AI 建议填入 ${res.updated_count} 条未审切片`, "good");
    } catch (err) {
      toast(err.message, "error");
    }
  }
  $("btnDashApplyAiTrash").addEventListener("click", () => applyAiDrafts(["Trash_淘汰"]));
  $("btnDashApplyAiAll").addEventListener("click", () => applyAiDrafts(null));

  // Stem Inspector bindings
  $("stemSessionSelect").addEventListener("change", (e) => {
    if (e.target.value) loadStemSession(e.target.value);
  });
  $("btnCreateStemSession").addEventListener("click", async () => {
    const dir = $("stemNewDirInput").value.trim();
    const name = $("stemNewNameInput").value.trim();
    if (!dir) {
      toast("请先选择或填写分离后的干音文件夹路径", "warn");
      return;
    }
    try {
      const res = await api("/api/stems/sessions", {
        method: "POST",
        body: JSON.stringify({ source_dir: dir, name }),
      });
      await refreshStemSessions(res.session.session_id);
      toast(`已加载干音目录：${res.session.name}`, "good");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });
  $("btnDeleteStemSession").addEventListener("click", async () => {
    if (!state.activeStemSessionId) return;
    const ok = await studioConfirm({
      title: "删除干音验毒批次记录",
      message: "确认删除当前干音验毒批次记录吗？",
      sub: "仅删除本地 JSON 质检记录，绝不删除任何原干音音频文件。",
      okText: "确认删除记录",
      danger: true,
    });
    if (!ok) return;
    try {
      await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}`, { method: "DELETE" });
      stopStemPolling();
      try {
        stemAudioPlayer.pause();
        stemAudioPlayer.removeAttribute("src");
        stemAudioPlayer.load();
      } catch (_) {}
      state.activeStemSessionId = "";
      localStorage.removeItem("audio_studio_last_stem_session");
      await refreshStemSessions();
      toast("已删除干音验毒记录", "good");
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("btnStemScanCpu").addEventListener("click", async () => {
    if (!state.activeStemSessionId) return;
    try {
      const res = await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/scan_cpu`, {
        method: "POST",
      });
      renderStemWorkStatus(res.work);
      startStemPolling();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("btnStemStartAi").addEventListener("click", async () => {
    if (!state.activeStemSessionId) return;
    if (!state.aiConfig || !state.aiConfig.has_api_key) {
      toast("请先配置 Gemini API Key", "warn");
      openAiConfigModal();
      return;
    }
    try {
      const res = await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/ai/start`, {
        method: "POST",
        body: JSON.stringify({
          audio_mode: $("stemAiModeSelect").value,
          skip_analyzed: $("chkStemSkipDone").checked,
          concurrency: Number($("stemConcurrencySelect").value) || 3,
        }),
      });
      renderStemWorkStatus(res.work);
      startStemPolling();
      toast(`已启动 Gemini 混响/和声检测（共 ${res.work.total} 首）`, "info");
    } catch (err) {
      toast(err.message, "error", 4500);
    }
  });
  $("btnStemStopAi").addEventListener("click", async () => {
    if (!state.activeStemSessionId) return;
    try {
      await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/ai/stop`, { method: "POST" });
      toast("已发送停止信号，正在保存已完成部分...", "info");
    } catch (err) {
      toast(`发送停止信号失败: ${err.message}`, "error");
    }
  });

  $("stemFilterTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".pill-tab");
    if (!tab) return;
    state.stemFilterMode = tab.dataset.sfilter || "all";
    $("stemFilterTabs").querySelectorAll(".pill-tab").forEach((t) => t.classList.toggle("active", t === tab));
    renderStemTable();
  });
  $("stemSearchInput").addEventListener("input", (e) => {
    state.stemSearchText = e.target.value;
    renderStemTable();
  });
  $("stemSortSelect").addEventListener("change", (e) => {
    state.stemSortMode = e.target.value || "name";
    renderStemTable();
  });

  async function batchStemDecision(decision, title, msg, danger = false) {
    if (!state.activeStemSessionId) return;
    const targets = getFilteredSortedStemItems();
    if (!targets.length) {
      toast("当前筛选下没有可操作的干音曲目", "warn");
      return;
    }
    const ok = await studioConfirm({
      title,
      message: `${msg}（共 ${targets.length} 首曲目）`,
      sub: "仅更新干音质检记录，绝不移动或删除原始干音文件。",
      okText: "确认批量操作",
      danger,
    });
    if (!ok) return;
    try {
      const rels = targets.map((it) => it.rel_path);
      const res = await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/decision`, {
        method: "POST",
        body: JSON.stringify({ rel_paths: rels, manual_decision: decision }),
      });
      const rset = new Set(rels);
      state.stemItems.forEach((it) => {
        if (rset.has(it.rel_path)) it.manual_decision = decision;
      });
      state.stemStats = res.stats;
      renderStemCounts();
      renderStemTable();
      toast(`已批量更新 ${res.updated_count} 首干音裁决`, "good");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  $("btnStemBatchKeep").addEventListener("click", () =>
    batchStemDecision("keep_clean", "批量标为保留", "确认将当前筛选列表中的曲目全部标为人工「保留」吗？", false)
  );
  $("btnStemBatchReject").addEventListener("click", () =>
    batchStemDecision("reject_dirty", "批量标为拉黑", "确认将当前筛选列表中的曲目全部标为人工「拉黑」吗？", true)
  );
  $("btnStemBatchReset").addEventListener("click", () =>
    batchStemDecision(null, "清空人工覆盖", "确认清空当前筛选列表中的人工裁决覆盖、恢复跟随 AI 建议吗？", false)
  );
  $("btnOpenCleanStemDir").addEventListener("click", () => {
    openLocalFolder(state.lastCleanStemDir);
  });
  $("stemTableBody").addEventListener("click", async (e) => {
    if (!state.activeStemSessionId) return;
    const playBtn = e.target.closest(".btn-stem-play");
    if (playBtn) {
      const rp = playBtn.dataset.rp;
      const mode = playBtn.dataset.mode || "original";
      const player = $("stemAudioPlayer");
      player.src = `/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/audio?rel_path=${encodeURIComponent(rp)}&mode=${mode}`;
      $("stemNowPlaying").textContent = `正在试听 [${mode === "digest" ? "35秒摘要" : "原曲"}]: ${rp}`;
      player.play().catch(() => {});
      return;
    }
    const decBtn = e.target.closest(".stem-dec-btn");
    if (decBtn) {
      const rp = decBtn.dataset.rp;
      const dec = decBtn.dataset.dec;
      const item = state.stemItems.find((x) => x.rel_path === rp);
      const nextDec = item && item.manual_decision === dec ? null : dec;
      try {
        const res = await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/decision`, {
          method: "POST",
          body: JSON.stringify({ rel_paths: [rp], manual_decision: nextDec }),
        });
        if (item) item.manual_decision = nextDec;
        state.stemStats = res.stats;
        renderStemCounts();
        renderStemTable();
      } catch (err) {
        toast(err.message, "error");
      }
      return;
    }
    const aiOneBtn = e.target.closest(".btn-stem-ai-one");
    if (aiOneBtn) {
      if (!state.aiConfig || !state.aiConfig.has_api_key) {
        toast("请先配置 Gemini API Key", "warn");
        openAiConfigModal();
        return;
      }
      const rp = aiOneBtn.dataset.rp;
      try {
        const res = await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/ai/start`, {
          method: "POST",
          body: JSON.stringify({
            audio_mode: $("stemAiModeSelect").value,
            rel_paths: [rp],
            skip_analyzed: false,
            concurrency: 1,
          }),
        });
        renderStemWorkStatus(res.work);
        startStemPolling();
      } catch (err) {
        toast(err.message, "error", 4000);
      }
    }
  });

  $("btnOpenCleanStemExport").addEventListener("click", () => {
    if (!state.activeStemSessionId) return;
    $("cleanStemExportModal").classList.remove("hidden");
  });
  $("btnCloseCleanStemExport").addEventListener("click", () => $("cleanStemExportModal").classList.add("hidden"));
  $("btnCancelCleanStemExport").addEventListener("click", () => $("cleanStemExportModal").classList.add("hidden"));
  $("btnConfirmCleanStemExport").addEventListener("click", async () => {
    if (!state.activeStemSessionId) return;
    const btn = $("btnConfirmCleanStemExport");
    btn.disabled = true;
    btn.textContent = "复制中...";
    try {
      const res = await api(`/api/stems/sessions/${encodeURIComponent(state.activeStemSessionId)}/export_clean`, {
        method: "POST",
        body: JSON.stringify({
          target_dir: $("cleanStemOutDir").value.trim(),
          only_confirmed: $("chkCleanOnlyConfirmed").checked,
          include_caution: $("chkCleanIncludeCaution").checked,
        }),
      });
      $("cleanStemExportModal").classList.add("hidden");
      state.lastCleanStemDir = res.output_dir || "";
      $("stemExportBannerText").textContent = `已复制 ${res.copied_count} 首干净干音（${(res.total_duration_sec / 60).toFixed(1)}m）至：${res.output_dir}`;
      $("stemExportBanner").classList.remove("hidden");
      toast(`已复制 ${res.copied_count} 首干净干音 (${(res.total_duration_sec / 60).toFixed(1)}m)`, "good", 5000);
    } catch (err) {
      toast(err.message, "error", 4500);
    } finally {
      btn.disabled = false;
      btn.textContent = "确认复制到新文件夹";
    }
  });

  window.AudioStudioBridge = {
    getActiveTaskId: () => state.activeTaskId,
    getTasks: () => state.tasks,
    toast,
    api,
    escapeHtml,
    renderBarChart,
    renderStackedBar,
  };

  syncWaveViewControls();
  initUiPrefs();
  refreshAiConfig();
  refreshExternalScorerConfig();
  refreshTasks().catch((err) => {
    toast(`初始化失败: ${err.message}`, "error", 5000);
  });
})();
