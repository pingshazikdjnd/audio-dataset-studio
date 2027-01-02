(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  function bridge() {
    return window.AudioStudioBridge || {};
  }

  function toast(msg, type = "info", ms = 3200) {
    if (bridge().toast) return bridge().toast(msg, type, ms);
    console.log(`[Packer ${type}]`, msg);
  }

  async function api(url, options = {}) {
    if (bridge().api) return bridge().api(url, options);
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    return data;
  }

  function escapeHtml(s) {
    if (bridge().escapeHtml) return bridge().escapeHtml(s);
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderBarChart(container, rows) {
    if (bridge().renderBarChart) return bridge().renderBarChart(container, rows);
  }

  function renderStackedBar(trackEl, legendEl, segments) {
    if (bridge().renderStackedBar) return bridge().renderStackedBar(trackEl, legendEl, segments);
  }

  function naturalCompare(a, b) {
    const as = String(a || "");
    const bs = String(b || "");
    return as.localeCompare(bs, undefined, { numeric: true, sensitivity: "base" });
  }

  function fmtPct(ratio) {
    return `${(Number(ratio || 0) * 100).toFixed(1)}%`;
  }

  function fmtKhz(hz) {
    if (hz === null || hz === undefined || !Number.isFinite(Number(hz)) || Number(hz) <= 0) return "--";
    return `${(Number(hz) / 1000).toFixed(2)} kHz`;
  }

  function bwBadgeClass(tier) {
    if (tier === "le_11_5k") return "badge-danger";
    if (tier === "11_5k_14k") return "badge-warn";
    if (tier === "14k_15k") return "badge-info";
    if (tier === "15k_16k") return "badge-info";
    if (tier === "gt_16k") return "badge-good";
    return "badge-muted";
  }

  const pkState = {
    initialized: false,
    sourcesData: null,
    sourceType: "export_summary", // "export_summary" | "task"
    activeSourceKey: "",
    bwView: "bins", // "bins" | "songs"
    f0BinMode: "fixed", // "fixed" | "adaptive"
    minHfExclusive: false,
    excludedSongs: new Set(),
    songFilterMode: "all", // "all" | "passing" | "low_bw" | "excluded"
    songSearch: "",
    songSortKey: "duration_sec",
    songSortDir: "desc",
    lastPreview: null,
    lastPackDir: "",
    previewTimer: null,
    previewSeq: 0,
    exportPollTimer: null,
    prevSamplingMode: "balanced_custom",
    bsUserEdited: false,
    recommendedBs: 16,
    recommendedEpochs: 200,
  };

  // ==================== Source Loading & UI Sync ====================

  function updateTaskLabelCounts() {
    const tid = $("pkTaskSelect")?.value || "";
    const tasks = pkState.sourcesData?.tasks || [];
    const found = tasks.find((t) => t.task_id === tid);
    const counts = found?.label_counts || {};
    const durs = found?.label_duration_min || {};
    document.querySelectorAll("#pkLabelChecks .pk-lbl-stat").forEach((el) => {
      const lbl = el.dataset.lbl;
      const c = counts[lbl] || 0;
      const m = durs[lbl] || 0;
      el.textContent = `${c}条 · ${Number(m).toFixed(1)}m`;
    });
  }

  function setSourceType(srcType, shouldRefresh = false) {
    pkState.sourceType = srcType === "task" ? "task" : "export_summary";
    document.querySelectorAll("#pkSourceTypeTabs .pk-seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.src === pkState.sourceType);
    });
    $("pkSourceExportPanel").classList.toggle("hidden", pkState.sourceType !== "export_summary");
    $("pkSourceTaskPanel").classList.toggle("hidden", pkState.sourceType !== "task");
    if (shouldRefresh) {
      pkState.excludedSongs.clear();
      schedulePreview(true);
    }
  }

  function renderPackHistory(list) {
    const items = list || [];
    $("pkHistoryCount").textContent = `${items.length} 次`;
    if (!items.length) {
      $("pkHistoryList").innerHTML = `<div class="hint-text">尚无按需打包记录</div>`;
      return;
    }
    $("pkHistoryList").innerHTML = items
      .map((item) => {
        const dirEsc = escapeHtml(item.pack_dir || "");
        const zipBadge = item.zip_path ? `<span class="badge badge-good">ZIP</span>` : "";
        const modeMap = {
          balanced_custom: "模式A 均衡微调",
          proportional: "模式B 原比例",
          full: "模式C 全量",
        };
        const modeTxt = modeMap[item.sampling_mode] || item.sampling_mode || "";
        return `
          <div class="history-item">
            <div class="history-head">
              <strong>${escapeHtml(item.created_at || "")}</strong>
              <div class="header-right-cluster">
                ${zipBadge}
                <span class="badge badge-info">${escapeHtml(item.recommended_sample_rate || "--")}</span>
                <button class="btn btn-ghost btn-xs pk-btn-open-dir" data-dir="${dirEsc}" type="button" title="在资源管理器中打开目录">
                  <svg class="ico ico-xs"><use href="#ico-external"/></svg>打开
                </button>
              </div>
            </div>
            <div class="mono" style="font-size:11px;color:var(--text-muted);word-break:break-all">${escapeHtml(item.dir_name || dirEsc)}</div>
            <div style="margin-top:4px;font-size:12px">
              训练 <strong>${item.train_count || 0}</strong> 条 (<strong>${Number(item.train_duration_min || 0).toFixed(2)}m</strong>)
              · 验证 <strong>${item.val_count || 0}</strong> 条
              · ${escapeHtml(modeTxt)} · seed=${escapeHtml(item.seed)}
            </div>
          </div>
        `;
      })
      .join("");
  }

  async function loadSources(autoLoadPreview = false) {
    try {
      const data = await api("/api/packer/sources");
      pkState.sourcesData = data;

      // Populate export_summary dropdown
      const esSel = $("pkExportSummarySelect");
      const prevEs = esSel.value;
      const summaries = data.export_summaries || [];
      if (summaries.length) {
        esSel.innerHTML = summaries
          .map((s) => {
            const alignedTag = s.loudness_aligned ? "已对齐响度" : "未归一化";
            const label = `${s.dir_name} · ${s.task_name} (${s.count}条 / ${Number(s.total_duration_min).toFixed(1)}m · ${alignedTag})`;
            return `<option value="${escapeHtml(s.path)}">${escapeHtml(label)}</option>`;
          })
          .join("");
        if (prevEs && summaries.some((s) => s.path === prevEs)) {
          esSel.value = prevEs;
        } else if (!$("pkExportSummaryPath").value.trim()) {
          esSel.value = summaries[0].path;
          $("pkExportSummaryPath").value = summaries[0].path;
        }
      } else {
        esSel.innerHTML = `<option value="">（exports/ 目录下暂无 export_summary.json，可点右侧浏览选择）</option>`;
      }

      // Populate task dropdown
      const taskSel = $("pkTaskSelect");
      const prevTask = taskSel.value || (bridge().getActiveTaskId ? bridge().getActiveTaskId() : "");
      const tasks = data.tasks || [];
      if (tasks.length) {
        taskSel.innerHTML = tasks
          .map(
            (t) =>
              `<option value="${escapeHtml(t.task_id)}">${escapeHtml(t.name)} (${t.approved_count}条已过审 · ${Number(t.approved_duration_min).toFixed(1)}m)</option>`
          )
          .join("");
        if (prevTask && tasks.some((t) => t.task_id === prevTask)) {
          taskSel.value = prevTask;
        }
      } else {
        taskSel.innerHTML = `<option value="">（暂无审核任务）</option>`;
      }
      updateTaskLabelCounts();
      renderPackHistory(data.pack_history || []);

      if (autoLoadPreview) {
        if (!pkState.initialized) {
          pkState.initialized = true;
          if (summaries.length) {
            setSourceType("export_summary", false);
          } else if (tasks.length) {
            setSourceType("task", false);
          }
        }
        const canRun =
          (pkState.sourceType === "export_summary" && Boolean($("pkExportSummaryPath").value.trim() || esSel.value)) ||
          (pkState.sourceType === "task" && Boolean(taskSel.value));
        if (canRun) {
          await refreshPreview();
        }
      }
    } catch (err) {
      toast(`加载打包数据源失败: ${err.message}`, "error", 4500);
    }
  }

  // ==================== Config Collection ====================

  function getSelectedSamplingMode() {
    const checked = document.querySelector('input[name="pkSamplingMode"]:checked');
    return checked ? checked.value : "balanced_custom";
  }

  function syncSamplingControlStates() {
    const mode = getSelectedSamplingMode();
    const unlimited = mode === "full" || $("pkUnlimitedDur").checked;
    if (mode === "full") {
      $("pkUnlimitedDur").checked = true;
    }
    $("pkUnlimitedDur").disabled = mode === "full";
    $("pkTargetMin").disabled = unlimited;

    // Mode cards active highlight
    document.querySelectorAll("#pkSamplingModeRadios .pk-mode-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.mode === mode);
    });

    // Target min preset active highlight
    const curMin = Number($("pkTargetMin").value) || 0;
    document.querySelectorAll("#pkTargetMinPresets .cap-preset-btn").forEach((btn) => {
      const m = Number(btn.dataset.min);
      btn.classList.toggle("active", m === 0 ? unlimited : !unlimited && Math.abs(curMin - m) < 0.01);
    });

    // Zone policy visibility & states (Mode A)
    const showZoneBox = mode === "balanced_custom";
    $("pkZonePolicyBox").classList.toggle("hidden", !showZoneBox);

    const isAdaptive = pkState.f0BinMode === "adaptive";
    $("pkRowMidLow").classList.toggle("hidden", isAdaptive);
    $("pkRowMidHigh").classList.toggle("hidden", isAdaptive);
    $("pkRowMidAdaptive").classList.toggle("hidden", !isAdaptive);
    $("pkLblLow").textContent = isAdaptive ? "偏低 (< M-4)" : "低音 (<250 Hz)";
    $("pkLblHigh").textContent = isAdaptive ? "偏高 (> M+4)" : "高音 (>370 Hz)";

    $("pkLowMaxPct").disabled = $("pkLowKeepAll").checked;
    $("pkHighMaxPct").disabled = $("pkHighKeepAll").checked;

    // Duration filter inputs
    const durOn = $("pkEnableDurFilter").checked;
    $("pkMinDur").disabled = !durOn;
    $("pkMaxDur").disabled = !durOn;

    // Val count input
    $("pkValCount").disabled = !$("pkEnableVal").checked;

    // HF preset buttons active state
    const curHz = Number($("pkMinHfInput").value) || 0;
    document.querySelectorAll("#pkMinHfPresets .cap-preset-btn").forEach((btn) => {
      const hz = Number(btn.dataset.hz);
      const exc = btn.dataset.exc === "1";
      const match =
        hz === 0
          ? curHz <= 0
          : Math.abs(curHz - hz) < 1 && Boolean(pkState.minHfExclusive) === exc;
      btn.classList.toggle("active", match);
    });
  }

  function readPackerPayload() {
    const labels = Array.from(document.querySelectorAll("#pkLabelChecks input[type=checkbox]:checked")).map(
      (el) => el.value
    );
    const summaryPath = ($("pkExportSummaryPath").value.trim() || $("pkExportSummarySelect").value || "").trim();
    const taskId = $("pkTaskSelect").value || "";

    const sourceKey =
      pkState.sourceType === "export_summary"
        ? `exp::${summaryPath}`
        : `task::${taskId}::${labels.join(",")}`;
    if (pkState.activeSourceKey && pkState.activeSourceKey !== sourceKey) {
      pkState.excludedSongs.clear();
    }
    pkState.activeSourceKey = sourceKey;

    const parseOptNum = (id) => {
      const raw = $(id).value.trim();
      if (!raw) return null;
      const n = Number(raw);
      return Number.isFinite(n) && n > 0 ? n : null;
    };

    const mode = getSelectedSamplingMode();
    const highRaw = ($("pkHighMaxPct")?.value ?? "").trim();
    const highPctParsed = highRaw === "" ? 20 : Number(highRaw);
    return {
      source: {
        source_type: pkState.sourceType,
        task_id: taskId,
        labels: labels,
        summary_path: summaryPath,
      },
      filters: {
        min_hf_cutoff_hz: Math.max(0, Number($("pkMinHfInput").value) || 0),
        min_hf_exclusive: Boolean(pkState.minHfExclusive),
        enable_duration_filter: $("pkEnableDurFilter").checked,
        min_duration_sec: Math.max(0, Number($("pkMinDur").value) || 0),
        max_duration_sec: Math.max(0, Number($("pkMaxDur").value) || 0),
        excluded_song_groups: Array.from(pkState.excludedSongs),
      },
      sampling: {
        f0_bin_mode: pkState.f0BinMode,
        sampling_mode: mode,
        unlimited_duration: mode === "full" || $("pkUnlimitedDur").checked,
        target_minutes: Math.max(0.5, Number($("pkTargetMin").value) || 50.0),
        seed: Number.isFinite(Number($("pkSeedInput").value)) ? Math.trunc(Number($("pkSeedInput").value)) : 42,
        zone_policies: {
          low_keep_all: $("pkLowKeepAll").checked,
          low_max_pct: $("pkLowKeepAll").checked ? null : parseOptNum("pkLowMaxPct"),
          mid_low_max_pct: parseOptNum("pkMidLowMaxPct"),
          mid_high_max_pct: parseOptNum("pkMidHighMaxPct"),
          mid_max_pct: parseOptNum("pkMidAdaptiveMaxPct"),
          high_keep_all: $("pkHighKeepAll").checked,
          high_max_pct: Number.isFinite(highPctParsed) ? highPctParsed : 20,
        },
        enable_val_holdout: $("pkEnableVal").checked,
        val_count: Math.max(0, Math.min(30, Math.trunc(Number($("pkValCount").value) || 3))),
        create_zip: $("pkCreateZip").checked,
        pack_prefix: $("pkPackPrefix").value.trim(),
        output_dir: $("pkOutputDir").value.trim(),
      },
    };
  }

  // ==================== Preview API & Rendering ====================

  function schedulePreview(immediate = false) {
    syncSamplingControlStates();
    if (pkState.previewTimer) clearTimeout(pkState.previewTimer);
    if (immediate) {
      refreshPreview();
      return;
    }
    pkState.previewTimer = setTimeout(() => {
      refreshPreview();
    }, 180);
  }

  async function refreshPreview() {
    syncSamplingControlStates();
    const payload = readPackerPayload();
    if (payload.source.source_type === "export_summary" && !payload.source.summary_path) {
      return;
    }
    if (payload.source.source_type === "task" && (!payload.source.task_id || !payload.source.labels.length)) {
      $("pkPreviewStatus").textContent = payload.source.task_id ? "请先勾选切片标签" : "未选任务";
      return;
    }

    const seq = ++pkState.previewSeq;
    $("pkPreviewStatus").textContent = "计算中...";
    try {
      const data = await api("/api/packer/preview", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (seq !== pkState.previewSeq) return; // stale response
      pkState.lastPreview = data;
      renderAll(data);
      $("pkPreviewStatus").textContent = "预演已同步";
    } catch (err) {
      if (seq !== pkState.previewSeq) return;
      $("pkPreviewStatus").textContent = "预览失败";
      toast(`体检分析失败: ${err.message}`, "error", 4500);
    }
  }

  function renderAll(data) {
    const meta = data.source_meta || {};
    const raw = data.raw_summary || {};
    const flt = data.filtered_summary || {};
    const sel = data.selected_train_summary || {};

    // Source badge & warnings
    const modeBadge = $("pkSourceModeBadge");
    if (meta.already_aligned) {
      modeBadge.className = "badge badge-good";
      modeBadge.textContent = `${meta.label || "导出包"} · 无损 copy2 复用`;
    } else {
      modeBadge.className = "badge badge-info";
      modeBadge.textContent = `${meta.label || "审核任务池"} · 导出时归一化 -23 LUFS`;
    }

    const warnBox = $("pkSourceWarnings");
    if (data.warnings && data.warnings.length) {
      warnBox.classList.remove("hidden");
      warnBox.innerHTML = data.warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join("");
    } else {
      warnBox.classList.add("hidden");
      warnBox.textContent = "";
    }

    renderHealthPanel(flt);
    renderOverviewKpis(raw, flt);
    renderBandwidthSection(flt);
    renderF0Section(flt);
    renderSongTable(data.songs || []);
    renderDryRunComparison(raw, flt, sel, data.val_summary || {});
    renderOutputPreview(data.output_preview || null);
    updateStepsEstimator();
  }

  function renderOutputPreview(outPlan) {
    const dirEl = $("pkOutPreviewDir");
    const zipRow = $("pkOutPreviewZipRow");
    const zipEl = $("pkOutPreviewZip");
    if (!dirEl) return;
    if (!outPlan) {
      dirEl.textContent = "--";
      if (zipRow) zipRow.classList.add("hidden");
      return;
    }
    const dirStr = String(outPlan.pack_dir || "");
    const sep = dirStr.includes("/") && !dirStr.includes("\\") ? "/" : "\\";
    dirEl.textContent = dirStr.endsWith(sep) ? dirStr : `${dirStr}${sep}`;
    if (outPlan.zip_path) {
      zipRow.classList.remove("hidden");
      zipEl.textContent = outPlan.zip_path;
    } else {
      zipRow.classList.add("hidden");
      zipEl.textContent = "";
    }
  }

  function renderHealthPanel(flt) {
    const ov = flt.overview || {};
    const checks = flt.health_checks || [];
    const badge = $("pkHealthBadge");
    const listEl = $("pkHealthList");

    if (!ov.count) {
      badge.className = "badge badge-muted";
      badge.textContent = "当前池为空";
      listEl.innerHTML = `<div class="hint-text" style="margin:0">过滤后暂无可用切片，请降低带宽下限、放宽时长限制或重新勾选歌曲。</div>`;
      return;
    }

    const dangerCnt = checks.filter((c) => c.severity === "danger").length;
    const warnCnt = checks.filter((c) => c.severity === "warn").length;
    if (dangerCnt > 0) {
      badge.className = "badge badge-danger";
      badge.textContent = `${dangerCnt} 项高危预警 · 不阻断导出`;
    } else if (warnCnt > 0) {
      badge.className = "badge badge-warn";
      badge.textContent = `${warnCnt} 项提醒 · 不阻断导出`;
    } else {
      badge.className = "badge badge-good";
      badge.textContent = "体检健康";
    }

    listEl.innerHTML = checks
      .map((c) => {
        const sevCls = c.severity === "danger" ? "sev-danger" : c.severity === "warn" ? "sev-warn" : "sev-info";
        const iconSvg =
          c.severity === "danger"
            ? `<svg class="ico ico-sm ico-danger"><use href="#ico-alert"/></svg>`
            : c.severity === "warn"
            ? `<svg class="ico ico-sm ico-warn"><use href="#ico-alert"/></svg>`
            : `<svg class="ico ico-sm ico-cyan"><use href="#ico-sparkles"/></svg>`;
        const actionBtn = c.action
          ? `<button class="btn ${c.severity === "danger" ? "btn-primary" : "btn-warning"} btn-xs pk-btn-health-action" data-action="${escapeHtml(c.action)}" type="button">${escapeHtml(c.action_label || "一键应用")}</button>`
          : "";
        return `
          <div class="health-item ${sevCls}">
            <div class="health-item-text">
              <div class="health-item-title">${iconSvg}<span>${escapeHtml(c.title)}</span></div>
              <div class="health-item-detail">${escapeHtml(c.detail)}</div>
            </div>
            ${actionBtn}
          </div>
        `;
      })
      .join("");
  }

  function renderOverviewKpis(raw, flt) {
    const rOv = raw.overview || {};
    const fOv = flt.overview || {};
    const top = fOv.top_song || {};
    const sh = fOv.short_clips || {};

    $("pkKpiCount").textContent = `${fOv.count || 0} 条`;
    $("pkKpiCountSub").textContent = `过滤前底池 ${rOv.count || 0} 条`;

    $("pkKpiDur").textContent = `${Number(fOv.total_duration_min || 0).toFixed(2)} m`;
    $("pkKpiDurSub").textContent = `过滤前 ${Number(rOv.total_duration_min || 0).toFixed(2)} m`;

    $("pkKpiSongs").textContent = `${fOv.song_count || 0} 首`;
    $("pkKpiSongsSub").textContent = `底池共 ${rOv.song_count || 0} 首`;

    $("pkKpiTopSong").textContent = fOv.count ? fmtPct(top.ratio) : "--";
    $("pkKpiTopSongSub").textContent = fOv.count
      ? `${top.song_group} · ${Number(top.duration_min || 0).toFixed(2)}m`
      : "--";

    $("pkKpiAvgDur").textContent = fOv.count ? `${Number(fOv.avg_duration_sec || 0).toFixed(2)} s` : "--";

    $("pkKpiShort").textContent = `${sh.count || 0} 条`;
    $("pkKpiShortSub").textContent = `条数 ${fmtPct(sh.count_ratio)} · 时长 ${fmtPct(sh.duration_ratio)}`;
  }

  function renderBandwidthSection(flt) {
    const bw = flt.bandwidth || {};
    const rec = flt.recommended_sample_rate || {};

    $("pkBwMedian").textContent = fmtKhz(bw.median_hf_hz);
    $("pkBwP95").textContent = fmtKhz(bw.p95_hf_hz);
    $("pkBwMax").textContent = fmtKhz(bw.max_hf_hz);
    $("pkBwLe14").textContent = fmtPct(bw.le_14k_ratio);
    $("pkBwGe15").textContent = fmtPct(bw.ge_15k_ratio);

    const bins = bw.bins || [];
    const fillMap = {
      le_11_5k: "fill-danger",
      "11_5k_14k": "fill-warn",
      "14k_15k": "fill-info",
      "15k_16k": "fill-cyan",
      gt_16k: "fill-good",
    };
    const segMap = {
      le_11_5k: "seg-danger",
      "11_5k_14k": "seg-warn",
      "14k_15k": "seg-info",
      "15k_16k": "seg-cyan",
      gt_16k: "seg-good",
    };

    renderStackedBar(
      $("pkBwStack"),
      null,
      bins.map((b) => ({
        label: b.label,
        value: b.duration_sec,
        cls: segMap[b.key] || "seg-info",
      }))
    );

    renderBarChart(
      $("pkBwChart"),
      bins.map((b) => ({
        label: b.label,
        value: b.duration_sec,
        fillClass: fillMap[b.key] || "fill-info",
        text: `${b.count}条 · ${Number(b.duration_min).toFixed(2)}m (${fmtPct(b.ratio)})`,
      }))
    );

    $("pkRecSrVal").textContent = rec.recommended || "--";
    $("pkRecSrReason").textContent = rec.reason || "--";

    // Per-song aggregated bandwidth view
    const tiers = bw.song_tiers || [];
    $("pkBwSongTierStrip").innerHTML = tiers
      .map(
        (t) =>
          `<span class="pk-chip">${escapeHtml(t.label)} <strong class="mono">${t.song_count}首</strong> (${Number(t.duration_min).toFixed(1)}m)</span>`
      )
      .join("");

    const bwSongs = bw.songs_by_bw || [];
    if (!bwSongs.length) {
      $("pkBwSongsBody").innerHTML = `<tr><td colspan="4" class="hint-text" style="text-align:center">暂无歌曲数据</td></tr>`;
    } else {
      $("pkBwSongsBody").innerHTML = bwSongs
        .map((s) => {
          const lockedTag = s.is_locked_low
            ? `<span class="badge badge-danger" style="margin-left:5px">低带宽锁定</span>`
            : "";
          const rangeStr =
            s.min_hf_hz !== null && s.max_hf_hz !== null && Math.abs(s.max_hf_hz - s.min_hf_hz) > 10
              ? ` (${Math.round(s.min_hf_hz)}~${Math.round(s.max_hf_hz)})`
              : "";
          return `
            <tr>
              <td class="mono"><strong>${escapeHtml(s.song_group)}</strong>${lockedTag}</td>
              <td class="mono"><span class="badge ${bwBadgeClass(s.tier_key)}">${s.median_hf_hz !== null ? `${Math.round(s.median_hf_hz)} Hz` : "--"}</span><span style="color:var(--text-muted);font-size:10.5px">${escapeHtml(rangeStr)}</span></td>
              <td class="mono">${s.count}条 · ${Number(s.duration_min).toFixed(2)}m</td>
              <td style="text-align:right">
                <button class="btn btn-ghost btn-xs pk-btn-toggle-song" data-sg="${escapeHtml(s.song_group)}" type="button">踢出该曲</button>
              </td>
            </tr>
          `;
        })
        .join("");
    }
  }

  function renderF0Section(flt) {
    const f0 = flt.f0 || {};
    const hasF0 = (f0.measured_count || 0) > 0;

    $("pkF0Med").textContent = hasF0 ? `${Number(f0.median_hz).toFixed(1)} Hz (${f0.median_note})` : "--";
    $("pkF0LowP").textContent = hasF0
      ? `${Math.round(f0.p5_hz)} ${f0.p5_note} / ${Math.round(f0.p10_hz)} ${f0.p10_note}`
      : "--";
    $("pkF0HighP").textContent = hasF0
      ? `${Math.round(f0.p90_hz)} ${f0.p90_note} / ${Math.round(f0.p95_hz)} ${f0.p95_note}`
      : "--";
    $("pkF0MinMax").textContent = hasF0
      ? `${Math.round(f0.min_hz)} ${f0.min_note} ~ ${Math.round(f0.max_hz)} ${f0.max_note}`
      : "--";

    const ab = f0.adaptive_bounds || {};
    const hintEl = $("pkF0AdaptiveHint");
    if (f0.mode === "adaptive" && hasF0) {
      hintEl.classList.remove("hidden");
      hintEl.textContent = `自适应基准中位数 M = ${ab.median_hz} Hz (${ab.median_note}, MIDI ${ab.median_midi}) ｜ M-4 = ${ab.low_hz} Hz (${ab.low_note}) ｜ M+4 = ${ab.high_hz} Hz (${ab.high_note})`;
    } else {
      hintEl.classList.add("hidden");
    }

    const bins = f0.bins || [];
    const fillMap = {
      low: "fill-info",
      mid_low: "fill-good",
      mid: "fill-good",
      mid_high: "fill-cyan",
      high: "fill-warn",
    };
    const segMap = {
      low: "seg-info",
      mid_low: "seg-good",
      mid: "seg-good",
      mid_high: "seg-cyan",
      high: "seg-warn",
    };

    renderStackedBar(
      $("pkF0Stack"),
      null,
      bins.map((b) => ({
        label: b.label,
        value: b.duration_sec,
        cls: segMap[b.key] || "seg-good",
      }))
    );

    renderBarChart(
      $("pkF0Chart"),
      bins.map((b) => ({
        label: b.label,
        value: b.duration_sec,
        fillClass: fillMap[b.key] || "fill-good",
        text: `${b.count}条 · ${Number(b.duration_min).toFixed(2)}m (${fmtPct(b.ratio)})`,
      }))
    );

    const tw = f0.three_way || {};
    $("pkF0ThreeWayText").textContent = hasF0
      ? `${fmtPct(tw.low_ratio)} (${Number(tw.low_min).toFixed(1)}m) : ${fmtPct(tw.mid_ratio)} (${Number(tw.mid_min).toFixed(1)}m) : ${fmtPct(tw.high_ratio)} (${Number(tw.high_min).toFixed(1)}m)`
      : "--";
  }

  function getVisibleSongs(songs) {
    const q = pkState.songSearch.trim().toLowerCase();
    const flt = pkState.songFilterMode;
    return songs.filter((s) => {
      if (q && !String(s.song_group || "").toLowerCase().includes(q)) return false;
      if (flt === "passing" && !s.passes_filters) return false;
      if (flt === "low_bw" && (s.median_hf_hz === null || s.median_hf_hz > 14000)) return false;
      if (flt === "excluded" && s.included) return false;
      return true;
    });
  }

  function renderSongTable(songs) {
    const total = songs.length;
    const includedCnt = songs.filter((s) => s.included).length;
    const activePassCnt = songs.filter((s) => s.included && s.passes_filters).length;
    $("pkSongSummaryBadge").textContent = `${includedCnt} / ${total} 首已勾选（${activePassCnt} 首通过过滤）`;
    $("pkFilterSongNote").textContent =
      pkState.excludedSongs.size > 0
        ? `${includedCnt}/${total} 首（踢出 ${pkState.excludedSongs.size} 首）`
        : `${total}/${total} 首（${activePassCnt} 首通过）`;

    const visible = getVisibleSongs(songs);
    const k = pkState.songSortKey;
    const dir = pkState.songSortDir === "asc" ? 1 : -1;

    visible.sort((a, b) => {
      if (k === "song_group") return naturalCompare(a.song_group, b.song_group) * dir;
      const av = a[k] ?? (k === "median_lufs" ? a.median_peak_dbfs : null);
      const bv = b[k] ?? (k === "median_lufs" ? b.median_peak_dbfs : null);
      if (av === null && bv === null) return naturalCompare(a.song_group, b.song_group);
      if (av === null) return 1;
      if (bv === null) return -1;
      if (av !== bv) return (av - bv) * dir;
      return naturalCompare(a.song_group, b.song_group);
    });

    // Update sort indicators
    document.querySelectorAll(".pk-sortable-table th.pk-th-sort").forEach((th) => {
      const ico = th.querySelector(".pk-sort-ico");
      if (!ico) return;
      if (th.dataset.sort === k) {
        ico.textContent = pkState.songSortDir === "asc" ? "▲" : "▼";
      } else {
        ico.textContent = "";
      }
    });

    const masterChk = $("pkSongMasterCheck");
    if (visible.length) {
      masterChk.checked = visible.every((s) => s.included);
      masterChk.indeterminate = !masterChk.checked && visible.some((s) => s.included);
    } else {
      masterChk.checked = false;
      masterChk.indeterminate = false;
    }

    if (!visible.length) {
      $("pkSongTableBody").innerHTML = `<tr><td colspan="7" class="hint-text" style="text-align:center">没有匹配的歌曲分组</td></tr>`;
      return;
    }

    $("pkSongTableBody").innerHTML = visible
      .map((s) => {
        const dimCls = !s.included || !s.passes_filters ? "pk-row-dim" : "";
        const cntTxt =
          s.count !== s.raw_count ? `${s.count} / ${s.raw_count}` : `${s.count}`;
        const durTxt =
          s.count !== s.raw_count
            ? `${Number(s.duration_min).toFixed(2)}m (${Number(s.raw_duration_min).toFixed(2)}m)`
            : `${Number(s.duration_min).toFixed(2)}m`;
        const hfHtml =
          s.median_hf_hz !== null
            ? `<span class="badge ${bwBadgeClass(s.bw_tier)} mono">${Math.round(s.median_hf_hz)} Hz</span>`
            : `<span class="badge badge-muted">--</span>`;
        const f0Txt =
          s.median_f0_hz !== null ? `${Number(s.median_f0_hz).toFixed(1)} Hz (${s.median_f0_note})` : "--";
        let loudTxt = "--";
        if (s.median_lufs !== null && s.median_lufs !== undefined) {
          loudTxt = `${Number(s.median_lufs).toFixed(1)} LUFS`;
        } else if (s.median_peak_dbfs !== null && s.median_peak_dbfs !== undefined) {
          loudTxt = `${Number(s.median_peak_dbfs).toFixed(1)} dBFS (pk)`;
        }
        return `
          <tr class="${dimCls}">
            <td style="text-align:center">
              <input class="pk-song-chk" type="checkbox" data-sg="${escapeHtml(s.song_group)}" ${s.included ? "checked" : ""}>
            </td>
            <td class="mono"><strong>${escapeHtml(s.song_group)}</strong></td>
            <td class="mono">${escapeHtml(cntTxt)}</td>
            <td class="mono">${escapeHtml(durTxt)}</td>
            <td>${hfHtml}</td>
            <td class="mono">${escapeHtml(f0Txt)}</td>
            <td class="mono">${escapeHtml(loudTxt)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderDryRunComparison(raw, flt, sel, val) {
    const rOv = raw.overview || {};
    const fOv = flt.overview || {};
    const sOv = sel.overview || {};
    const rBw = raw.bandwidth || {};
    const fBw = flt.bandwidth || {};
    const sBw = sel.bandwidth || {};
    const rTw = raw.f0?.three_way || {};
    const fTw = flt.f0?.three_way || {};
    const sTw = sel.f0?.three_way || {};

    const fmtTw = (tw) =>
      `${(Number(tw.low_ratio || 0) * 100).toFixed(1)}% : ${(Number(tw.mid_ratio || 0) * 100).toFixed(1)}% : ${(Number(tw.high_ratio || 0) * 100).toFixed(1)}%`;

    const rows = [
      ["总时长（分钟）", `${Number(rOv.total_duration_min || 0).toFixed(2)} m`, `${Number(fOv.total_duration_min || 0).toFixed(2)} m`, `${Number(sOv.total_duration_min || 0).toFixed(2)} m`],
      ["切片条数", `${rOv.count || 0} 条`, `${fOv.count || 0} 条`, `${sOv.count || 0} 条`],
      ["覆盖歌曲数", `${rOv.song_count || 0} 首`, `${fOv.song_count || 0} 首`, `${sOv.song_count || 0} 首`],
      ["单曲最大占比", fmtPct(rOv.top_song?.ratio), fmtPct(fOv.top_song?.ratio), `${fmtPct(sOv.top_song?.ratio)} (${sOv.top_song?.song_group || "--"})`],
      ["高频 >= 15 kHz", fmtPct(rBw.ge_15k_ratio), fmtPct(fBw.ge_15k_ratio), fmtPct(sBw.ge_15k_ratio)],
      ["高频 > 16 kHz", fmtPct(rBw.gt_16k_ratio), fmtPct(fBw.gt_16k_ratio), fmtPct(sBw.gt_16k_ratio)],
      ["F0 低 : 中 : 高", fmtTw(rTw), fmtTw(fTw), fmtTw(sTw)],
    ];

    $("pkCompareBody").innerHTML = rows
      .map(
        ([lbl, v1, v2, v3]) => `
          <tr>
            <td>${escapeHtml(lbl)}</td>
            <td class="mono">${escapeHtml(v1)}</td>
            <td class="mono">${escapeHtml(v2)}</td>
            <td class="mono pk-col-final">${escapeHtml(v3)}</td>
          </tr>
        `
      )
      .join("");

    // Final F0 chart
    $("pkFinalThreeWay").textContent = `低:中:高 = ${fmtTw(sTw)}`;
    const f0Bins = sel.f0?.bins || [];
    const fillMap = { low: "fill-info", mid_low: "fill-good", mid: "fill-good", mid_high: "fill-cyan", high: "fill-warn" };
    const segMap = { low: "seg-info", mid_low: "seg-good", mid: "seg-good", mid_high: "seg-cyan", high: "seg-warn" };
    renderStackedBar(
      $("pkFinalF0Stack"),
      null,
      f0Bins.map((b) => ({ label: b.label, value: b.duration_sec, cls: segMap[b.key] || "seg-good" }))
    );
    renderBarChart(
      $("pkFinalF0Chart"),
      f0Bins.map((b) => ({
        label: b.label,
        value: b.duration_sec,
        fillClass: fillMap[b.key] || "fill-good",
        text: `${b.count}条 · ${Number(b.duration_min).toFixed(2)}m (${fmtPct(b.ratio)})`,
      }))
    );

    // Val holdout preview
    const valItems = val.items || [];
    const valBadge = $("pkValSummaryBadge");
    valBadge.textContent = `${val.count || 0} 条 · ${Number(val.total_duration_sec || 0).toFixed(1)}s · ${val.song_count || 0} 首`;
    valBadge.className = `badge ${val.count ? "badge-good" : "badge-muted"} mono`;

    if (!valItems.length) {
      $("pkValList").innerHTML = `<div class="hint-text" style="margin:0">${$("pkEnableVal").checked ? "当前无可用验证留样" : "已关闭验证集自动扣留"}</div>`;
    } else {
      const czLabel = { low: "低音区", mid: "中音区", high: "高音区" };
      const czCls = { low: "badge-info", mid: "badge-good", high: "badge-warn" };
      $("pkValList").innerHTML = valItems
        .map((v, i) => {
          const origBadge =
            v.val_origin === "leftover"
              ? `<span class="badge badge-good">余料扣留</span>`
              : `<span class="badge badge-warn">边缘扣留</span>`;
          return `
            <div class="pk-val-item">
              <div class="pk-val-meta">
                <span class="mono" style="color:var(--text-muted)">#${i + 1}</span>
                <span class="badge ${czCls[v.coarse_zone] || "badge-muted"}">${escapeHtml(czLabel[v.coarse_zone] || v.coarse_zone)}</span>
                <strong class="mono">${escapeHtml(v.song_group)}</strong>
                <span class="mono" style="color:var(--text-muted)">${escapeHtml(v.source_rel_path)}</span>
              </div>
              <div class="pk-val-meta mono">
                <span>${Number(v.duration_sec).toFixed(2)}s</span>
                <span>${v.median_f0_hz ? `${Math.round(v.median_f0_hz)} Hz (${escapeHtml(v.median_f0_note)})` : "--"}</span>
                <span>${v.hf_cutoff_hz ? `${Math.round(v.hf_cutoff_hz)} Hz` : "--"}</span>
                ${origBadge}
              </div>
            </div>
          `;
        })
        .join("");
    }
  }

  function computeTrainingAdvice(sel) {
    const ov = sel?.overview || {};
    const bw = sel?.bandwidth || {};
    const f0 = sel?.f0 || {};

    const count = Number(ov.count || 0);
    const durMin = Math.max(0.1, Number(ov.total_duration_min || 0));
    const avgDur = Math.max(1.0, Number(ov.avg_duration_sec || 2.8));
    const songCount = Math.max(1, Number(ov.song_count || 1));
    const topSongRatio = Number(ov.top_song?.ratio || 0);
    const shortRatio = Number(ov.short_clips?.count_ratio || 0);
    const ge15kRatio = Number(bw.ge_15k_ratio || 0);
    const highRatio = Number(f0.three_way?.high_ratio || 0);
    const p5 = Number(f0.p5_hz || 0);
    const p95 = Number(f0.p95_hz || 0);
    const spanSemi = p5 > 0 && p95 > p5 ? 12 * Math.log2(p95 / p5) : 11.0;

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const round100 = (v) => Math.max(500, Math.round(v / 100) * 100);

    // 1) Multi-factor Batch Size recommendation:
    //    Balances step density (~45-55 steps/ep), per-clip VRAM/duration, and bucket drop-last stability.
    const stdBs = [4, 6, 8, 10, 12, 16, 20];
    const lenScale = clamp(3.0 / clamp(avgDur, 1.8, 6.5), 0.55, 1.12);
    const shortPenalty = 1.0 - 0.18 * clamp(shortRatio, 0, 0.6);
    const rawBs = (count / 52.0) * lenScale * shortPenalty;
    const maxSafeBs = Math.max(4, Math.min(20, Math.floor(count / 22)));
    let recBs = stdBs[0];
    let bestDiff = Infinity;
    for (const cand of stdBs) {
      if (cand > maxSafeBs && cand > 4) continue;
      const d = Math.abs(cand - rawBs);
      if (d < bestDiff) {
        bestDiff = d;
        recBs = cand;
      }
    }

    // 2) Multi-factor Sweet-Spot & Tolerance Steps:
    //    - Duration base (sublinear scaling with total minutes)
    //    - Clip length factor (shorter clips carry less audio per step -> slightly more steps)
    //    - F0 pitch span factor (wider vocal range needs more steps to master register transitions)
    //    - Song diversity & dominance factor (more songs resist overfitting; single-song dominance tightens cap)
    //    - High-frequency bandwidth factor (clean >=15k 40k material benefits from extra refinement steps)
    //    - High-pitch overload guard (>30% high pitch tightens upper bound slightly to avoid harshness)
    const baseMidSteps = 1150 * Math.pow(durMin, 0.52);
    const durLenFactor = clamp(Math.pow(3.0 / clamp(avgDur, 1.5, 6.0), 0.28), 0.85, 1.15);
    const f0SpanFactor = clamp(1.0 + (spanSemi - 11.0) * 0.015, 0.90, 1.15);
    const songBonus = clamp((Math.min(songCount, 50) - 12) * 0.003, -0.06, 0.10);
    const domPenalty = topSongRatio > 0.25 ? -Math.min(0.15, (topSongRatio - 0.25) * 0.5) : 0.0;
    const diversityFactor = 1.0 + songBonus + domPenalty;
    const bwFactor = ge15kRatio >= 0.85 ? 1.05 : ge15kRatio < 0.30 ? 0.96 : 1.0;
    const highGuard = highRatio > 0.30 ? 0.93 : 1.0;

    const totalFactor = clamp(durLenFactor * f0SpanFactor * diversityFactor * bwFactor * highGuard, 0.75, 1.32);
    const sweetMidSteps = round100(baseMidSteps * totalFactor);
    const sweetMinSteps = round100(sweetMidSteps * 0.78);
    const sweetMaxSteps = round100(sweetMidSteps * 1.22);
    const scanCapSteps = round100(sweetMidSteps * 1.35);

    return {
      count,
      durMin,
      avgDur,
      songCount,
      shortRatio,
      ge15kRatio,
      spanSemi,
      recBs,
      sweetMinSteps,
      sweetMidSteps,
      sweetMaxSteps,
      scanCapSteps,
    };
  }

  function updateStepsEstimator(autoApplyRec = false) {
    const sel = pkState.lastPreview?.selected_train_summary;
    const trainCount = Number(sel?.overview?.count || 0);
    const recBsBtn = $("pkBtnRecBs");
    const recEpBtn = $("pkBtnRecEp");
    const rationaleEl = $("pkStepsRationale");
    const totalLbl = $("pkEpochTotalLabel");
    const totalVal = $("pkEpochTotalSteps");
    const totalPill = totalVal ? totalVal.closest(".pk-step-pill-hl") : null;

    if (!trainCount) {
      if (recBsBtn) recBsBtn.textContent = "推荐 BS --";
      if (recEpBtn) recEpBtn.textContent = "建议 -- ep";
      $("pkStepsPerEpoch").textContent = "-- 步";
      if (totalVal) totalVal.textContent = "-- 步";
      if (totalPill) totalPill.classList.remove("is-good", "is-warn");
      $("pkEpoch4k").textContent = "-- ep";
      $("pkEpoch5k").textContent = "-- ep";
      $("pkEpoch6k").textContent = "-- ep";
      if (rationaleEl) rationaleEl.textContent = "载入数据后将综合总时长、切片均长、歌曲多样性、F0 音域跨度与高频带宽自动估算推荐参数。";
      return;
    }

    const adv = computeTrainingAdvice(sel);
    pkState.recommendedBs = adv.recBs;

    if (recBsBtn) recBsBtn.textContent = `推荐 BS ${adv.recBs}`;
    if (autoApplyRec || !pkState.bsUserEdited) {
      $("pkBatchSize").value = String(adv.recBs);
    }

    const bs = Math.max(1, Math.trunc(Number($("pkBatchSize").value) || adv.recBs));
    const epochs = Math.max(1, Math.trunc(Number($("pkTargetEpochs")?.value) || 200));

    // Floor matches DistributedBucketSampler drop_last behavior
    const stepsPerEpoch = Math.max(1, Math.floor(trainCount / bs));
    const totalSteps = stepsPerEpoch * epochs;

    const epMin = Math.max(1, Math.round(adv.sweetMinSteps / stepsPerEpoch));
    const epMid = Math.max(1, Math.round(adv.sweetMidSteps / stepsPerEpoch));
    const epCap = Math.max(1, Math.round(adv.scanCapSteps / stepsPerEpoch));
    // Round suggested cap epoch to nearest 10 for clean training config
    const recCapEp = Math.max(20, Math.round(epCap / 10) * 10);
    pkState.recommendedEpochs = recCapEp;

    if (recEpBtn) recEpBtn.textContent = `建议 ${recCapEp} ep`;
    if (totalLbl) totalLbl.textContent = `${epochs} 轮总步数`;
    $("pkStepsPerEpoch").textContent = `≈ ${stepsPerEpoch} 步`;
    if (totalVal) totalVal.textContent = `≈ ${totalSteps} 步`;

    if (totalPill) {
      const inZone = totalSteps >= adv.sweetMinSteps && totalSteps <= adv.scanCapSteps * 1.15;
      const outZone = totalSteps < adv.sweetMinSteps * 0.9 || totalSteps > adv.scanCapSteps * 1.35;
      totalPill.classList.toggle("is-good", inZone);
      totalPill.classList.toggle("is-warn", !inZone && outZone);
    }

    if ($("pkSweetMinLbl")) $("pkSweetMinLbl").textContent = `甜点起点 (${(adv.sweetMinSteps / 1000).toFixed(1)}k步)`;
    if ($("pkSweetMidLbl")) $("pkSweetMidLbl").textContent = `甜点核心 (${(adv.sweetMidSteps / 1000).toFixed(1)}k步)`;
    if ($("pkSweetCapLbl")) $("pkSweetCapLbl").textContent = `容错封顶 (${(adv.scanCapSteps / 1000).toFixed(1)}k步)`;
    $("pkEpoch4k").textContent = `≈ ${epMin} ep`;
    $("pkEpoch5k").textContent = `≈ ${epMid} ep`;
    $("pkEpoch6k").textContent = `≈ ${epCap} ep`;

    if (rationaleEl) {
      const saveEvery = epMid <= 100 ? 10 : epMid <= 180 ? 15 : 20;
      rationaleEl.textContent =
        `综合因子：${adv.durMin.toFixed(1)}m / ${adv.count}条（均长 ${adv.avgDur.toFixed(2)}s，短切片 ${(adv.shortRatio * 100).toFixed(0)}%）· ` +
        `${adv.songCount}首 · F0 跨度 ${adv.spanSemi.toFixed(1)} 半音 · >=15k ${(adv.ge15kRatio * 100).toFixed(0)}% ｜ ` +
        `建议每 ${saveEvery} ep 存权重，重点盲听 ${epMin}~${epCap} ep 区间挑甜点。`;
    }
  }

  // ==================== Async Pack Export Execution ====================

  function stopExportPolling() {
    if (pkState.exportPollTimer) {
      clearTimeout(pkState.exportPollTimer);
      pkState.exportPollTimer = null;
    }
  }

  function renderExportProgress(st) {
    const wrap = $("pkProgressWrap");
    if (!st || (!st.running && st.done === 0 && !st.error)) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const pct = Number(st.percent || 0).toFixed(1);
    $("pkProgressBar").style.width = `${pct}%`;
    $("pkProgressDetail").textContent = `${st.done} / ${st.total} (${pct}%) · ${st.elapsed_sec}s`;
    $("pkProgressText").textContent = st.error
      ? `打包失败: ${st.error}`
      : st.running
      ? `${st.current_file || "处理中..."}`
      : "打包导出完成";
  }

  function renderPackResult(res) {
    pkState.lastPackDir = res.pack_dir || "";
    $("pkResultCard").classList.remove("hidden");
    $("pkOutDir").textContent = res.pack_dir || "";
    if (res.zip_path) {
      $("pkOutZipRow").classList.remove("hidden");
      $("pkOutZip").textContent = res.zip_path;
    } else {
      $("pkOutZipRow").classList.add("hidden");
      $("pkOutZip").textContent = "";
    }
    const ov = res.selected_train_summary?.overview || {};
    const val = res.val_summary || {};
    const rec = res.selected_train_summary?.recommended_sample_rate?.recommended || "--";
    const copyMode = res.lossless_copy ? "无损复制 (shutil.copy2)" : "响度归一化 (-23.0 LUFS / -1.0 dBFS)";
    $("pkOutStats").textContent = `训练集 ${ov.count || 0} 条 (${Number(ov.total_duration_min || 0).toFixed(2)} 分钟，覆盖 ${ov.song_count || 0} 首) ｜ 验证集 ${val.count || 0} 条 ｜ 方式：${copyMode} ｜ 推荐采样率：${rec}`;

    const logsEl = $("pkOutLogs");
    if (res.processing_logs && res.processing_logs.length) {
      logsEl.classList.remove("hidden");
      logsEl.innerHTML =
        `<strong>处理日志 (${res.processing_logs.length})：</strong><br>` +
        res.processing_logs.map(escapeHtml).join("<br>");
    } else {
      logsEl.classList.add("hidden");
    }
  }

  async function executePackExport() {
    const payload = readPackerPayload();
    if (payload.source.source_type === "task" && !payload.source.labels.length) {
      toast("请至少勾选一个已审切片标签", "warn");
      return;
    }
    const btn = $("pkBtnExport");
    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "打包导出中...";
    stopExportPolling();
    try {
      const startRes = await api("/api/packer/export/start", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderExportProgress(startRes.export);
      let errCount = 0;
      const poll = async () => {
        try {
          const stRes = await api("/api/packer/export/status");
          errCount = 0;
          const exp = stRes.export;
          renderExportProgress(exp);
          if (!exp.running) {
            stopExportPolling();
            btn.disabled = false;
            btn.innerHTML = origHtml;
            if (exp.error) {
              toast(`打包导出失败: ${exp.error}`, "error", 5000);
            } else if (exp.result) {
              renderPackResult(exp.result);
              toast(
                exp.result.zip_path ? "数据集按需打包与 ZIP 压缩完成！" : "数据集按需打包导出完成！",
                "good",
                5000
              );
              await loadSources(false);
            }
            return;
          }
        } catch (err) {
          errCount += 1;
          if (errCount >= 3) {
            stopExportPolling();
            btn.disabled = false;
            btn.innerHTML = origHtml;
            toast(`查询打包状态失败: ${err.message}`, "error", 4500);
            return;
          }
        }
        pkState.exportPollTimer = setTimeout(poll, 260);
      };
      pkState.exportPollTimer = setTimeout(poll, 260);
    } catch (err) {
      btn.disabled = false;
      btn.innerHTML = origHtml;
      toast(`打包导出失败: ${err.message}`, "error", 5000);
    }
  }

  async function openFolder(dirPath) {
    if (!dirPath) return;
    try {
      await api("/api/open_folder", {
        method: "POST",
        body: JSON.stringify({ path: dirPath }),
      });
    } catch (err) {
      toast(`打开目录失败: ${err.message}`, "error", 4000);
    }
  }

  // ==================== Event Bindings ====================

  function bindEvents() {
    if (!$("tab-packer")) return;

    // Source type tabs
    $("pkSourceTypeTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-seg-btn");
      if (!btn) return;
      setSourceType(btn.dataset.src, true);
    });

    $("pkBtnRefreshSources").addEventListener("click", () => loadSources(true));

    $("pkExportSummarySelect").addEventListener("change", () => {
      const v = $("pkExportSummarySelect").value;
      if (v) {
        $("pkExportSummaryPath").value = v;
        pkState.excludedSongs.clear();
        schedulePreview(true);
      }
    });

    $("pkBtnLoadSummary").addEventListener("click", () => {
      pkState.excludedSongs.clear();
      schedulePreview(true);
    });

    $("pkBtnPickSummary").addEventListener("click", async () => {
      try {
        const res = await api("/api/pick_path", {
          method: "POST",
          body: JSON.stringify({
            mode: "file",
            file_kind: "json",
            title: "选择已有导出包的 export_summary.json",
            initial_dir: $("pkExportSummaryPath").value.trim() || "",
          }),
        });
        if (!res.cancelled && res.path) {
          $("pkExportSummaryPath").value = res.path;
          pkState.excludedSongs.clear();
          schedulePreview(true);
        }
      } catch (err) {
        toast(`选择文件失败: ${err.message}`, "error", 4000);
      }
    });

    $("pkTaskSelect").addEventListener("change", () => {
      updateTaskLabelCounts();
      pkState.excludedSongs.clear();
      schedulePreview(true);
    });

    $("pkLabelChecks").addEventListener("change", () => {
      pkState.excludedSongs.clear();
      schedulePreview(true);
    });

    $("pkBtnLoadTask").addEventListener("click", () => {
      pkState.excludedSongs.clear();
      schedulePreview(true);
    });

    // Health panel quick actions
    $("pkHealthList").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-btn-health-action");
      if (!btn) return;
      const action = btn.dataset.action;
      if (action === "set_min_hf_15000") {
        $("pkMinHfInput").value = "15000";
        pkState.minHfExclusive = false;
        toast("已一键应用 >= 15000 Hz 高频带宽过滤", "good");
        schedulePreview(true);
      } else if (action === "cap_high_20") {
        const radio = document.querySelector('input[name="pkSamplingMode"][value="balanced_custom"]');
        if (radio) radio.checked = true;
        $("pkHighKeepAll").checked = false;
        $("pkHighMaxPct").value = "20";
        toast("已将高音占比上限设为 20%（均衡微调模式）", "good");
        schedulePreview(true);
      }
    });

    // Bandwidth view tabs
    $("pkBwViewTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-seg-btn");
      if (!btn) return;
      pkState.bwView = btn.dataset.bwview;
      $("pkBwViewTabs").querySelectorAll(".pk-seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.bwview === pkState.bwView);
      });
      $("pkBwBinsPane").classList.toggle("hidden", pkState.bwView !== "bins");
      $("pkBwSongsPane").classList.toggle("hidden", pkState.bwView !== "songs");
    });

    // Per-song bandwidth view quick exclude
    $("pkBwSongsBody").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-btn-toggle-song");
      if (!btn) return;
      const sg = btn.dataset.sg;
      if (!sg) return;
      pkState.excludedSongs.add(sg);
      toast(`已临时踢出歌曲「${sg}」（可在下方歌曲表随时恢复）`, "info", 2400);
      schedulePreview(true);
    });

    // F0 mode toggle
    $("pkF0ModeTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-seg-btn");
      if (!btn) return;
      pkState.f0BinMode = btn.dataset.f0mode === "adaptive" ? "adaptive" : "fixed";
      $("pkF0ModeTabs").querySelectorAll(".pk-seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.f0mode === pkState.f0BinMode);
      });
      schedulePreview(true);
    });

    // Song table filters, search, sorting, checkboxes
    $("pkSongFilterTabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-seg-btn");
      if (!btn) return;
      pkState.songFilterMode = btn.dataset.sflt;
      $("pkSongFilterTabs").querySelectorAll(".pk-seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.sflt === pkState.songFilterMode);
      });
      if (pkState.lastPreview) renderSongTable(pkState.lastPreview.songs || []);
    });

    $("pkSongSearch").addEventListener("input", () => {
      pkState.songSearch = $("pkSongSearch").value;
      if (pkState.lastPreview) renderSongTable(pkState.lastPreview.songs || []);
    });

    document.querySelectorAll(".pk-sortable-table th.pk-th-sort").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (pkState.songSortKey === key) {
          pkState.songSortDir = pkState.songSortDir === "asc" ? "desc" : "asc";
        } else {
          pkState.songSortKey = key;
          pkState.songSortDir = key === "song_group" ? "asc" : "desc";
        }
        if (pkState.lastPreview) renderSongTable(pkState.lastPreview.songs || []);
      });
    });

    $("pkSongTableBody").addEventListener("change", (e) => {
      const chk = e.target.closest(".pk-song-chk");
      if (!chk) return;
      const sg = chk.dataset.sg;
      if (!sg) return;
      if (chk.checked) {
        pkState.excludedSongs.delete(sg);
      } else {
        pkState.excludedSongs.add(sg);
      }
      schedulePreview(true);
    });

    $("pkSongMasterCheck").addEventListener("change", () => {
      const songs = pkState.lastPreview?.songs || [];
      const visible = getVisibleSongs(songs);
      const checkAll = $("pkSongMasterCheck").checked;
      visible.forEach((s) => {
        if (checkAll) pkState.excludedSongs.delete(s.song_group);
        else pkState.excludedSongs.add(s.song_group);
      });
      schedulePreview(true);
    });

    $("pkBtnSongsCheckAll").addEventListener("click", () => {
      pkState.excludedSongs.clear();
      schedulePreview(true);
    });

    $("pkBtnSongsCheckPassing").addEventListener("click", () => {
      const songs = pkState.lastPreview?.songs || [];
      pkState.excludedSongs.clear();
      songs.forEach((s) => {
        if (!s.passes_filters) pkState.excludedSongs.add(s.song_group);
      });
      schedulePreview(true);
    });

    $("pkBtnSongsUncheckLowBw").addEventListener("click", () => {
      const songs = pkState.lastPreview?.songs || [];
      let cnt = 0;
      songs.forEach((s) => {
        if (s.median_hf_hz !== null && s.median_hf_hz <= 14000) {
          pkState.excludedSongs.add(s.song_group);
          cnt++;
        }
      });
      toast(`已取消勾选 ${cnt} 首中位带宽 <= 14 kHz 的歌曲`, "info");
      schedulePreview(true);
    });

    // Pre-filter controls
    $("pkMinHfPresets").addEventListener("click", (e) => {
      const btn = e.target.closest(".cap-preset-btn");
      if (!btn) return;
      $("pkMinHfInput").value = btn.dataset.hz;
      pkState.minHfExclusive = btn.dataset.exc === "1";
      schedulePreview(true);
    });

    $("pkMinHfInput").addEventListener("input", () => {
      pkState.minHfExclusive = false;
      schedulePreview(false);
    });

    ["pkEnableDurFilter", "pkMinDur", "pkMaxDur"].forEach((id) => {
      $(id).addEventListener(id === "pkEnableDurFilter" ? "change" : "input", () => schedulePreview(false));
    });

    // Sampling controls
    $("pkTargetMinPresets").addEventListener("click", (e) => {
      const btn = e.target.closest(".cap-preset-btn");
      if (!btn) return;
      const m = Number(btn.dataset.min);
      if (m === 0) {
        $("pkUnlimitedDur").checked = true;
      } else {
        if (getSelectedSamplingMode() === "full") {
          const r = document.querySelector('input[name="pkSamplingMode"][value="balanced_custom"]');
          if (r) r.checked = true;
        }
        $("pkUnlimitedDur").checked = false;
        $("pkTargetMin").value = String(m);
      }
      schedulePreview(true);
    });

    $("pkUnlimitedDur").addEventListener("change", () => schedulePreview(true));
    $("pkTargetMin").addEventListener("input", () => schedulePreview(false));

    $("pkSamplingModeRadios").addEventListener("change", () => {
      const mode = getSelectedSamplingMode();
      if (mode === "full") {
        $("pkUnlimitedDur").checked = true;
      } else if (pkState.prevSamplingMode === "full") {
        $("pkUnlimitedDur").checked = false;
      }
      pkState.prevSamplingMode = mode;
      schedulePreview(true);
    });

    [
      "pkLowKeepAll",
      "pkLowMaxPct",
      "pkMidLowMaxPct",
      "pkMidHighMaxPct",
      "pkMidAdaptiveMaxPct",
      "pkHighKeepAll",
      "pkHighMaxPct",
      "pkSeedInput",
      "pkEnableVal",
      "pkValCount",
      "pkCreateZip",
      "pkPackPrefix",
      "pkOutputDir",
    ].forEach((id) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener(el.type === "checkbox" ? "change" : "input", () => schedulePreview(false));
    });

    if ($("pkBtnPickOutputDir")) {
      $("pkBtnPickOutputDir").addEventListener("click", async () => {
        try {
          const res = await api("/api/pick_path", {
            method: "POST",
            body: JSON.stringify({
              mode: "directory",
              title: "选择最终训练数据集打包输出目录",
              initial_dir: $("pkOutputDir").value.trim() || pkState.sourcesData?.default_pack_dir || "",
            }),
          });
          if (!res.cancelled && res.path) {
            $("pkOutputDir").value = res.path;
            schedulePreview(true);
          }
        } catch (err) {
          toast(`选择输出目录失败: ${err.message}`, "error", 4000);
        }
      });
    }

    if ($("pkBtnResetOutputDir")) {
      $("pkBtnResetOutputDir").addEventListener("click", () => {
        $("pkOutputDir").value = "";
        toast("已恢复默认输出目录 exports/train_packs/", "info", 2200);
        schedulePreview(true);
      });
    }

    $("pkBtnNextSeed").addEventListener("click", () => {
      const cur = Number.isFinite(Number($("pkSeedInput").value)) ? Math.trunc(Number($("pkSeedInput").value)) : 42;
      $("pkSeedInput").value = String(cur + 1);
      schedulePreview(true);
    });

    // Training step estimator live update
    $("pkBatchSize").addEventListener("input", () => {
      pkState.bsUserEdited = true;
      updateStepsEstimator(false);
    });
    if ($("pkTargetEpochs")) {
      $("pkTargetEpochs").addEventListener("input", () => updateStepsEstimator(false));
    }
    if ($("pkBtnRecBs")) {
      $("pkBtnRecBs").addEventListener("click", () => {
        pkState.bsUserEdited = false;
        updateStepsEstimator(true);
      });
    }
    if ($("pkBtnRecEp")) {
      $("pkBtnRecEp").addEventListener("click", () => {
        if ($("pkTargetEpochs") && pkState.recommendedEpochs) {
          $("pkTargetEpochs").value = String(pkState.recommendedEpochs);
          updateStepsEstimator(false);
        }
      });
    }

    // Action buttons
    if ($("pkBtnJumpSongs")) {
      $("pkBtnJumpSongs").addEventListener("click", () => {
        const el = $("pkSongCard");
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "start" });
          el.classList.remove("flash-highlight");
          void el.offsetWidth;
          el.classList.add("flash-highlight");
        }
      });
    }
    $("pkBtnPreview").addEventListener("click", () => refreshPreview());
    $("pkBtnExport").addEventListener("click", () => executePackExport());

    $("pkBtnOpenPackDir").addEventListener("click", () => openFolder(pkState.lastPackDir));
    $("pkHistoryList").addEventListener("click", (e) => {
      const btn = e.target.closest(".pk-btn-open-dir");
      if (!btn) return;
      openFolder(btn.dataset.dir || "");
    });
  }

  bindEvents();
  syncSamplingControlStates();

  window.AudioPacker = {
    onTabActivate: async () => {
      await loadSources(true);
    },
    refreshPreview,
  };
})();
