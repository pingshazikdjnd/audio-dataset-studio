"""
Proportional dataset assembly preview and export engine with gentle loudness alignment.

Rules enforced:
- 100% non-destructive: source WAVs are read-only; outputs go into exports/<task_id>_<timestamp>/.
- Validation clips (`Val_验证留样` or optional auto-holdout 2 steady clips) NEVER enter `train_wavs/`.
- Gentle loudness alignment uses `pyloudnorm.Meter` to -23.0 LUFS + -1.0 dBFS linear peak
  protection ONLY (zero denoising, zero EQ, zero dynamic compression).
- Safe fallback to -3.0 dBFS peak normalization if `pyloudnorm` returns -inf/NaN or errors.
"""

from __future__ import annotations

import json
import math
import shutil
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from audio_analyzer import (
    analyze_wav,
    bandwidth_bin_key,
    infer_song_group,
    natural_sort_key,
    resolve_f0_profile,
)
from storage import EXPORTS_DIR, ensure_workspace_dirs, normalize_thresholds, now_iso, resolve_safe_clip_path

DEFAULT_EXPORT_CONFIG: dict[str, Any] = {
    "main_pool": "A_主力",  # "A_主力" | "B_备选" | "A+B"
    "enable_max_duration": False,  # Default OFF: export all human-approved clips without forced truncation
    "target_max_minutes": 15.0,
    "enable_high_cap": False,      # Default OFF: optional cap min(T_high, T_core * alpha / (1 - alpha))
    "high_max_ratio": 0.20,
    "target_min_minutes": 10.0,
    "balanced_sampling": True,
    "speech_dir": "",
    "speech_max_ratio": 0.25,
    "enable_loudness_norm": True,
    "target_lufs": -23.0,
    "peak_ceiling_dbfs": -1.0,
}


def _finite_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def normalize_export_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULT_EXPORT_CONFIG)
    if not isinstance(raw, dict) or not raw:
        return cfg
    main_pool = str(raw.get("main_pool") or "A_主力")
    if main_pool not in ("A_主力", "B_备选", "A+B"):
        main_pool = "A_主力"
    cfg["main_pool"] = main_pool
    cfg["enable_max_duration"] = bool(raw.get("enable_max_duration", False))
    cfg["target_max_minutes"] = max(0.5, min(600.0, _finite_float(raw.get("target_max_minutes"), 15.0)))
    cfg["enable_high_cap"] = bool(raw.get("enable_high_cap", False))
    cfg["high_max_ratio"] = max(0.0, min(0.95, _finite_float(raw.get("high_max_ratio"), 0.20)))
    cfg["target_min_minutes"] = max(0.0, min(600.0, _finite_float(raw.get("target_min_minutes"), 10.0)))
    if cfg["enable_max_duration"]:
        cfg["target_min_minutes"] = min(cfg["target_max_minutes"], cfg["target_min_minutes"])
    cfg["balanced_sampling"] = bool(raw.get("balanced_sampling", True))
    cfg["speech_dir"] = str(raw.get("speech_dir") or "").strip().strip('"').strip("'")
    cfg["speech_max_ratio"] = max(0.0, min(0.95, _finite_float(raw.get("speech_max_ratio"), 0.25)))
    cfg["enable_loudness_norm"] = bool(raw.get("enable_loudness_norm", True))
    cfg["target_lufs"] = max(-40.0, min(-6.0, _finite_float(raw.get("target_lufs"), -23.0)))
    cfg["peak_ceiling_dbfs"] = max(-12.0, min(-0.1, _finite_float(raw.get("peak_ceiling_dbfs"), -1.0)))
    return cfg


def _round_robin_by_group(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        grouped[str(it.get("song_group") or "default")].append(it)
    group_keys = sorted(grouped.keys(), key=natural_sort_key)
    for k in group_keys:
        grouped[k].sort(key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))

    ordered: list[dict[str, Any]] = []
    idx = 0
    while True:
        added_any = False
        for k in group_keys:
            bucket = grouped[k]
            if idx < len(bucket):
                ordered.append(bucket[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return ordered


def _select_within_budget(
    candidates: list[dict[str, Any]],
    budget_sec: float,
    balanced: bool,
) -> list[dict[str, Any]]:
    if budget_sec <= 0.0 or not candidates:
        return []
    ordered = (
        _round_robin_by_group(candidates)
        if balanced
        else sorted(candidates, key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))
    )
    selected: list[dict[str, Any]] = []
    acc = 0.0
    for item in ordered:
        dur = float(item.get("duration_sec") or 0.0)
        if dur <= 0.0:
            continue
        if acc + dur <= budget_sec + 1e-6:
            selected.append(item)
            acc += dur
    return selected


def _scan_speech_dir(speech_dir: str) -> tuple[list[dict[str, Any]], str | None]:
    """Quickly inspect optional dry speech WAV directory via soundfile headers."""
    if not speech_dir:
        return [], None
    root = Path(speech_dir).expanduser().resolve()
    if not root.is_dir():
        return [], f"说话干声目录不存在: {root}"

    clips: list[dict[str, Any]] = []
    for wav_file in sorted(root.rglob("*.wav"), key=lambda p: p.as_posix().lower()):
        if not wav_file.is_file():
            continue
        try:
            info = sf.info(str(wav_file))
            dur = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
            if dur < 1.0 or dur > 15.0:
                continue
            rel = wav_file.relative_to(root).as_posix()
            clips.append(
                {
                    "abs_path": str(wav_file),
                    "rel_path": rel,
                    "filename": wav_file.name,
                    "song_group": infer_song_group(rel),
                    "duration_sec": round(dur, 3),
                    "sample_rate": int(info.samplerate),
                    "hf_cutoff_hz": None,
                    "role": "speech",
                }
            )
        except Exception:
            continue
    return clips, None


def _compute_bandwidth_and_recommendation(
    train_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    bw_bins: dict[str, dict[str, Any]] = {
        "le_11_5k": {"label": "<= 11.5 kHz", "count": 0, "duration_sec": 0.0, "ratio": 0.0},
        "11_5k_14k": {"label": "11.5 ~ 14 kHz", "count": 0, "duration_sec": 0.0, "ratio": 0.0},
        "14k_16k": {"label": "14 ~ 16 kHz", "count": 0, "duration_sec": 0.0, "ratio": 0.0},
        "gt_16k": {"label": "> 16 kHz", "count": 0, "duration_sec": 0.0, "ratio": 0.0},
    }

    measured_count = 0
    measured_dur = 0.0
    le_16k_count = 0
    le_16k_dur = 0.0

    for rec in train_records:
        hf = rec.get("hf_cutoff_hz")
        if hf is None:
            continue
        hf_val = float(hf)
        dur = float(rec.get("duration_sec") or 0.0)
        key = bandwidth_bin_key(hf_val)
        bw_bins[key]["count"] += 1
        bw_bins[key]["duration_sec"] += dur
        measured_count += 1
        measured_dur += dur
        if hf_val <= 16000.0:
            le_16k_count += 1
            le_16k_dur += dur

    for b in bw_bins.values():
        b["duration_sec"] = round(b["duration_sec"], 2)
        b["ratio"] = round((b["duration_sec"] / measured_dur) if measured_dur > 0 else 0.0, 4)

    le_16k_dur_ratio = (le_16k_dur / measured_dur) if measured_dur > 0 else 0.0
    le_16k_cnt_ratio = (le_16k_count / measured_count) if measured_count > 0 else 0.0

    if measured_count == 0:
        rec_sr = {
            "recommended": "暂无样本",
            "le_16k_duration_ratio": 0.0,
            "le_16k_count_ratio": 0.0,
            "reason": "当前没有可导出的训练切片，请先完成人工盲审打标。",
        }
    elif le_16k_dur_ratio >= 0.70 or le_16k_cnt_ratio >= 0.70:
        rec_sr = {
            "recommended": "32k 或同带宽 RIN_E3 40k",
            "le_16k_duration_ratio": round(le_16k_dur_ratio, 4),
            "le_16k_count_ratio": round(le_16k_cnt_ratio, 4),
            "reason": (
                f"导出训练集中 <= 16 kHz 样本占比达 {le_16k_dur_ratio * 100:.1f}%"
                f"（按条数 {le_16k_cnt_ratio * 100:.1f}%，>= 70%），"
                "建议优先使用 32k 或同带宽 RIN_E3 40k 底模，避免高频空白区引入金属嘶声。"
            ),
        }
    else:
        rec_sr = {
            "recommended": "40k",
            "le_16k_duration_ratio": round(le_16k_dur_ratio, 4),
            "le_16k_count_ratio": round(le_16k_cnt_ratio, 4),
            "reason": (
                f"导出训练集中 > 16 kHz 满带宽样本占比达 {(1.0 - le_16k_dur_ratio) * 100:.1f}%"
                f"（<= 16 kHz 占 {le_16k_dur_ratio * 100:.1f}% < 70%），建议采用 40k 采样率训练。"
            ),
        }

    return bw_bins, rec_sr


def _compute_health_checks(
    train_records: list[dict[str, Any]],
    d_total: float,
    effective_high_f0_hz: float,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Non-blocking local export health checks (出炉体检警告面板):
    1) High-pitch zone share > 30% -> warn/danger + shortcut action to enable high cap
    2) Bandwidth mix: both 14~16 kHz and >17 kHz > 25% -> warn brightness mismatch
    3) <= 16 kHz >= 70% -> info/warn sample-rate alignment suggestion
    4) Single song_group > 35% -> warn single-song overfitting risk
    5) Total duration < 6 minutes -> warn consider supplementing
    """
    checks: list[dict[str, Any]] = []
    if d_total <= 0.0 or not train_records:
        return checks

    # 1) High-pitch zone ratio (>30%)
    high_zone_sec = 0.0
    for rec in train_records:
        dur = float(rec.get("duration_sec") or 0.0)
        f0 = float(rec.get("median_f0_hz") or 0.0)
        if rec.get("role") == "high" or (f0 > 0.0 and effective_high_f0_hz > 0.0 and f0 > effective_high_f0_hz):
            high_zone_sec += dur
    high_zone_ratio = high_zone_sec / d_total
    if high_zone_ratio > 0.30:
        checks.append(
            {
                "code": "high_pitch_ratio",
                "severity": "danger" if high_zone_ratio > 0.40 else "warn",
                "title": f"高音区时长占比偏高 ({high_zone_ratio * 100:.1f}% > 30%)",
                "detail": (
                    f"高音区累计 {high_zone_sec / 60.0:.2f} 分钟（占最终总时长 {high_zone_ratio * 100:.1f}%），"
                    "过高容易引发声带发实或电音风险，建议开启下方「高音占比上限」开关按比例压回安全范围。"
                ),
                "action": "enable_high_cap" if not cfg.get("enable_high_cap") else None,
            }
        )

    # 2 & 3) Bandwidth mix (14~16k & >17k simultaneously >25%) and <=16k >=70%
    measured_dur = 0.0
    band_14_16_dur = 0.0
    band_gt_17_dur = 0.0
    band_le_16_dur = 0.0
    for rec in train_records:
        hf = rec.get("hf_cutoff_hz")
        if hf is None:
            continue
        hf_val = float(hf)
        dur = float(rec.get("duration_sec") or 0.0)
        measured_dur += dur
        if 14000.0 <= hf_val <= 16000.0:
            band_14_16_dur += dur
        if hf_val > 17000.0:
            band_gt_17_dur += dur
        if hf_val <= 16000.0:
            band_le_16_dur += dur

    if measured_dur > 0.0:
        r_14_16 = band_14_16_dur / measured_dur
        r_gt_17 = band_gt_17_dur / measured_dur
        r_le_16 = band_le_16_dur / measured_dur
        if r_14_16 > 0.25 and r_gt_17 > 0.25:
            checks.append(
                {
                    "code": "bandwidth_mixed",
                    "severity": "warn",
                    "title": f"高频亮度混杂风险（14~16 kHz 占 {r_14_16 * 100:.1f}%，>17 kHz 占 {r_gt_17 * 100:.1f}%）",
                    "detail": (
                        "直播 AAC 截断源与满带宽录音室源同时各自超过 25%，可能导致模型高频泛音忽明忽暗；"
                        "建议训练时统一采用 32k 或同带宽底模，或在盲审中尽量保持音源带宽一致。"
                    ),
                    "action": None,
                }
            )
        if r_le_16 >= 0.70:
            checks.append(
                {
                    "code": "sr_align_32k",
                    "severity": "info",
                    "title": f"采样率对齐建议（<= 16 kHz 占比 {r_le_16 * 100:.1f}% >= 70%）",
                    "detail": (
                        "大部分导出切片高频上限在 16 kHz 以内，建议训练采样率优先对齐 32k 或同带宽 RIN_E3 40k，"
                        "避免 40k/48k 在高频空白区引入金属嘶声。"
                    ),
                    "action": None,
                }
            )

    # 4) Single song_group > 35%
    group_durs: dict[str, float] = defaultdict(float)
    for rec in train_records:
        sg = str(rec.get("song_group") or "default")
        group_durs[sg] += float(rec.get("duration_sec") or 0.0)
    if group_durs:
        top_group, top_dur = max(group_durs.items(), key=lambda kv: kv[1])
        top_ratio = top_dur / d_total
        if top_ratio > 0.35:
            checks.append(
                {
                    "code": "single_group_dominance",
                    "severity": "warn",
                    "title": f"单曲过拟合风险（分组「{top_group}」占比 {top_ratio * 100:.1f}% > 35%）",
                    "detail": (
                        f"单曲「{top_group}」占最终训练集 {top_dur / 60.0:.2f} 分钟，容易让模型偏向该曲混响或唱腔；"
                        "建议补充其他歌曲切片，或开启总时长上限并保持「按歌曲分组均衡抽样」。"
                    ),
                    "action": None,
                }
            )

    # 5) Total duration < 6 minutes
    if d_total < 360.0:
        checks.append(
            {
                "code": "duration_short",
                "severity": "warn",
                "title": f"最终总时长不足 6 分钟（当前 {d_total / 60.0:.2f} 分钟）",
                "detail": (
                    "训练素材偏少可能导致音色泛化不足，建议继续盲审补充 A_主力、把主力池切换为「A_主力 + B_备选」，"
                    "或填入无 BGM 说话干声目录按比例补量。"
                ),
                "action": None,
            }
        )

    return checks


def plan_export(manifest: dict[str, Any], raw_config: dict[str, Any] | None) -> dict[str, Any]:
    """
    Deterministic dry-run plan for dataset assembly.
    Defaults to FULL export of all human-approved slices (no forced truncation);
    total duration cap and high-pitch ratio cap min(T_high, T_core * alpha / (1 - alpha))
    are opt-in switches.
    """
    cfg = normalize_export_config(raw_config)
    source_dir = manifest["source_dir"]
    items = list(manifest.get("items", {}).values())
    thresholds = normalize_thresholds(manifest.get("thresholds"))
    f0_profile = resolve_f0_profile(items, thresholds)
    eff_high_f0_hz = float(f0_profile["effective_high_f0_hz"])
    warnings: list[str] = []

    main_labels = (
        {"A_主力"}
        if cfg["main_pool"] == "A_主力"
        else {"B_备选"}
        if cfg["main_pool"] == "B_备选"
        else {"A_主力", "B_备选"}
    )

    main_candidates: list[dict[str, Any]] = []
    high_candidates: list[dict[str, Any]] = []

    for it in items:
        hl = it.get("human_label")
        if not hl:
            continue
        dur = _finite_float(it.get("duration_sec"), 0.0)
        if dur <= 0.0:
            continue
        try:
            abs_p = resolve_safe_clip_path(source_dir, it["rel_path"])
        except Exception:
            warnings.append(f"跳过缺失或不可访问文件: {it.get('rel_path')}")
            continue

        enriched = dict(it)
        enriched["abs_path"] = str(abs_p)

        if hl in main_labels:
            enriched["role"] = "main"
            main_candidates.append(enriched)
        elif hl == "C_干净高音":
            enriched["role"] = "high"
            high_candidates.append(enriched)

    enable_max_dur = bool(cfg["enable_max_duration"])
    enable_high_cap = bool(cfg["enable_high_cap"])
    max_sec = float(cfg["target_max_minutes"]) * 60.0 if enable_max_dur else float("inf")
    min_sec = float(cfg["target_min_minutes"]) * 60.0
    high_max_ratio = float(cfg["high_max_ratio"])
    speech_max_ratio = float(cfg["speech_max_ratio"])
    balanced = bool(cfg["balanced_sampling"])

    avail_main_sec = sum(float(x.get("duration_sec") or 0.0) for x in main_candidates)
    avail_high_sec = sum(float(x.get("duration_sec") or 0.0) for x in high_candidates)

    # Main selection
    if enable_max_dur:
        if enable_high_cap and avail_main_sec > max_sec and high_max_ratio > 0.0 and avail_high_sec > 0.0:
            reserved_high = min(avail_high_sec, max_sec * high_max_ratio)
            main_budget = max(0.0, max_sec - reserved_high)
        else:
            main_budget = max_sec
        selected_main = _select_within_budget(main_candidates, main_budget, balanced)
    else:
        selected_main = (
            _round_robin_by_group(main_candidates)
            if balanced
            else sorted(main_candidates, key=lambda x: str(x.get("rel_path") or "").lower())
        )
    d_main = sum(float(x.get("duration_sec") or 0.0) for x in selected_main)

    # High-pitch selection: full export by default, or min(T_high, T_core * alpha / (1 - alpha)) when cap enabled
    if enable_high_cap:
        if d_main > 0.0 and high_max_ratio > 0.0:
            ratio_cap_high = d_main * (high_max_ratio / max(1e-6, 1.0 - high_max_ratio))
            high_budget = min(avail_high_sec, ratio_cap_high)
            if enable_max_dur:
                high_budget = min(high_budget, max(0.0, max_sec - d_main))
        else:
            high_budget = 0.0
        selected_high = _select_within_budget(high_candidates, high_budget, balanced)
    elif enable_max_dur:
        high_budget = max(0.0, max_sec - d_main)
        selected_high = _select_within_budget(high_candidates, high_budget, balanced)
    else:
        selected_high = (
            _round_robin_by_group(high_candidates)
            if balanced
            else sorted(high_candidates, key=lambda x: str(x.get("rel_path") or "").lower())
        )
    d_high = sum(float(x.get("duration_sec") or 0.0) for x in selected_high)

    # Optional dry speech supplement: trigger cleanly when total singing duration < target_min_minutes
    selected_speech: list[dict[str, Any]] = []
    speech_avail_count = 0
    speech_avail_sec = 0.0
    if cfg["speech_dir"]:
        speech_clips, speech_err = _scan_speech_dir(cfg["speech_dir"])
        if speech_err:
            warnings.append(speech_err)
        else:
            speech_avail_count = len(speech_clips)
            speech_avail_sec = sum(float(x["duration_sec"]) for x in speech_clips)
            singing_total = d_main + d_high
            if singing_total < min_sec and speech_max_ratio > 0.0 and singing_total > 0.0:
                deficit_to_min = max(0.0, min_sec - singing_total)
                ratio_cap_speech = singing_total * (
                    speech_max_ratio / max(1e-6, 1.0 - speech_max_ratio)
                )
                speech_budget = min(deficit_to_min, ratio_cap_speech)
                if enable_max_dur:
                    speech_budget = min(speech_budget, max(0.0, max_sec - singing_total))
                selected_speech = _select_within_budget(speech_clips, speech_budget, balanced)

    d_speech = sum(float(x.get("duration_sec") or 0.0) for x in selected_speech)
    d_total = d_main + d_high + d_speech

    train_records = selected_main + selected_high + selected_speech
    bw_dist, rec_sr = _compute_bandwidth_and_recommendation(train_records)
    health_checks = _compute_health_checks(train_records, d_total, eff_high_f0_hz, cfg)

    def _ratio(part: float) -> float:
        return round(part / d_total, 4) if d_total > 0 else 0.0

    return {
        "config": cfg,
        "warnings": warnings,
        "health_checks": health_checks,
        "available": {
            "main_count": len(main_candidates),
            "main_duration_sec": round(avail_main_sec, 2),
            "high_count": len(high_candidates),
            "high_duration_sec": round(avail_high_sec, 2),
            "speech_count": speech_avail_count,
            "speech_duration_sec": round(speech_avail_sec, 2),
        },
        "train_summary": {
            "count": len(train_records),
            "total_duration_sec": round(d_total, 2),
            "total_duration_min": round(d_total / 60.0, 2),
            "breakdown": {
                "main": {
                    "count": len(selected_main),
                    "duration_sec": round(d_main, 2),
                    "duration_min": round(d_main / 60.0, 2),
                    "ratio": _ratio(d_main),
                },
                "high": {
                    "count": len(selected_high),
                    "duration_sec": round(d_high, 2),
                    "duration_min": round(d_high / 60.0, 2),
                    "ratio": _ratio(d_high),
                },
                "speech": {
                    "count": len(selected_speech),
                    "duration_sec": round(d_speech, 2),
                    "duration_min": round(d_speech / 60.0, 2),
                    "ratio": _ratio(d_speech),
                },
            },
        },
        "bandwidth_distribution": bw_dist,
        "recommended_sample_rate": rec_sr,
        "_selected_main": selected_main,
        "_selected_high": selected_high,
        "_selected_speech": selected_speech,
        "_eff_high_f0_hz": eff_high_f0_hz,
    }


def preview_export(manifest: dict[str, Any], raw_config: dict[str, Any] | None) -> dict[str, Any]:
    plan = plan_export(manifest, raw_config)
    return {k: v for k, v in plan.items() if not k.startswith("_")}


def _export_single_wav(
    src_path: Path,
    dst_path: Path,
    enable_loudness_norm: bool,
    target_lufs: float,
    peak_ceiling_dbfs: float,
) -> dict[str, Any]:
    """
    Export one WAV file.
    If enable_loudness_norm is True: gentle linear alignment to target_lufs with linear
    peak ceiling protection at peak_ceiling_dbfs (no EQ, no denoising, no compression).
    Fallback on pyloudnorm error/-inf: peak normalize to -3.0 dBFS.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not enable_loudness_norm:
        shutil.copyfile(src_path, dst_path)
        return {
            "processed": False,
            "lufs_before": None,
            "gain_applied_db": 0.0,
            "peak_limited": False,
            "fallback_used": False,
            "log": None,
        }

    info = sf.info(str(src_path))
    subtype = info.subtype if info.subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT") else "PCM_16"
    audio, sr = sf.read(str(src_path), dtype="float64", always_2d=False)
    sr = int(sr)

    had_non_finite = not bool(np.all(np.isfinite(audio)))
    if had_non_finite:
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)

    peak_limit = 10.0 ** (peak_ceiling_dbfs / 20.0)
    fallback_db = min(peak_ceiling_dbfs, -3.0)
    fallback_peak_target = 10.0 ** (fallback_db / 20.0)

    lufs_before: float | None = None
    gain_db = 0.0
    peak_limited = False
    fallback_used = False
    log_msg: str | None = None

    try:
        meter = pyln.Meter(sr)
        measured = float(meter.integrated_loudness(audio))
        if not math.isfinite(measured) or measured <= -70.0 or measured >= 10.0:
            raise ValueError(f"integrated_loudness out of range: {measured}")
        lufs_before = round(measured, 2)
        gain_db = target_lufs - measured
        gain_linear = 10.0 ** (gain_db / 20.0)
        out_audio = audio * gain_linear

        peak_after = float(np.max(np.abs(out_audio))) if out_audio.size > 0 else 0.0
        if peak_after > peak_limit and peak_after > 0.0:
            scale = peak_limit / peak_after
            out_audio = out_audio * scale
            gain_db += 20.0 * math.log10(scale)
            peak_limited = True
        if had_non_finite:
            log_msg = f"检测到异常 NaN/Inf 采样并已清理: {src_path.name}"
    except Exception as exc:
        fallback_used = True
        peak_raw = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak_raw > 1e-9 and math.isfinite(peak_raw):
            scale = fallback_peak_target / peak_raw
            out_audio = audio * scale
            gain_db = 20.0 * math.log10(scale)
        else:
            out_audio = audio
            gain_db = 0.0
        log_msg = (
            f"短切片或响度测量异常，已安全回退至 {fallback_db:.1f} dBFS 峰值归一化: "
            f"{src_path.name} ({exc})"
        )

    # Final hard safety clip at ±1.0 just for numerical precision safety
    if not bool(np.all(np.isfinite(out_audio))):
        out_audio = np.nan_to_num(out_audio, nan=0.0, posinf=1.0, neginf=-1.0)
    out_audio = np.clip(out_audio, -1.0, 1.0)
    sf.write(str(dst_path), out_audio, sr, subtype=subtype)

    return {
        "processed": True,
        "lufs_before": lufs_before,
        "gain_applied_db": round(gain_db, 2),
        "peak_limited": peak_limited,
        "fallback_used": fallback_used,
        "log": log_msg,
    }


def run_export(
    manifest: dict[str, Any],
    raw_config: dict[str, Any] | None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Execute proportional export into exports/<task_id>_<YYYYMMDD_HHMMSS>/."""
    ensure_workspace_dirs()
    plan = plan_export(manifest, raw_config)
    cfg = plan["config"]

    selected_main: list[dict[str, Any]] = plan["_selected_main"]
    selected_high: list[dict[str, Any]] = plan["_selected_high"]
    selected_speech: list[dict[str, Any]] = plan["_selected_speech"]
    eff_high_f0_hz = float(plan.get("_eff_high_f0_hz") or 370.0)

    train_items = selected_main + selected_high + selected_speech
    if not train_items:
        raise ValueError("没有可导出的切片，请先完成人工盲审打标（如 A_主力 / B_备选 / C_干净高音）。")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_id = manifest["task_id"]
    staging_dir = EXPORTS_DIR / f".tmp_{task_id}_{ts}_{uuid.uuid4().hex[:8]}"
    train_dir = staging_dir / "train_wavs"
    train_dir.mkdir(parents=True, exist_ok=False)

    processing_logs: list[str] = list(plan.get("warnings") or [])
    file_mapping: list[dict[str, Any]] = []

    try:
        # Analyze hf_cutoff_hz for exported speech clips so bandwidth stats are complete
        for sp in selected_speech:
            if sp.get("hf_cutoff_hz") is None:
                try:
                    metrics = analyze_wav(Path(sp["abs_path"]), sp["rel_path"])
                    sp["hf_cutoff_hz"] = metrics.get("hf_cutoff_hz")
                except Exception:
                    pass

        total_n = len(train_items)
        if progress_cb:
            progress_cb(0, total_n, "开始处理并写入 train_wavs/...")

        # Export train_wavs with flat ASCII-safe sequential filenames for cloud/local training
        for idx, item in enumerate(train_items, start=1):
            role = item.get("role", "main")
            out_name = f"{idx:04d}_{role}.wav"
            dst_path = train_dir / out_name
            src_path = Path(item["abs_path"])
            proc = _export_single_wav(
                src_path=src_path,
                dst_path=dst_path,
                enable_loudness_norm=bool(cfg["enable_loudness_norm"]),
                target_lufs=float(cfg["target_lufs"]),
                peak_ceiling_dbfs=float(cfg["peak_ceiling_dbfs"]),
            )
            if proc["log"]:
                processing_logs.append(f"[{out_name}] {proc['log']}")
            file_mapping.append(
                {
                    "exported_path": f"train_wavs/{out_name}",
                    "role": role,
                    "source_rel_path": item.get("rel_path"),
                    "song_group": item.get("song_group"),
                    "duration_sec": item.get("duration_sec"),
                    "hf_cutoff_hz": item.get("hf_cutoff_hz"),
                    "median_f0_hz": item.get("median_f0_hz"),
                    "lufs_before": proc["lufs_before"],
                    "gain_applied_db": proc["gain_applied_db"],
                    "peak_limited": proc["peak_limited"],
                    "fallback_used": proc["fallback_used"],
                }
            )
            if progress_cb:
                progress_cb(idx, total_n, out_name)

        # Recompute bandwidth, recommendation & health checks including any newly analyzed speech clips
        bw_dist, rec_sr = _compute_bandwidth_and_recommendation(train_items)
        d_total = sum(float(x.get("duration_sec") or 0.0) for x in train_items)
        health_checks = _compute_health_checks(train_items, d_total, eff_high_f0_hz, cfg)

        # Claim unique target directory name atomically
        base_dir_name = f"{task_id}_{ts}"
        export_dir = EXPORTS_DIR / base_dir_name
        suffix = 2
        while True:
            try:
                staging_dir.rename(export_dir)
                break
            except OSError:
                if export_dir.exists():
                    export_dir = EXPORTS_DIR / f"{base_dir_name}_{suffix}"
                    suffix += 1
                    continue
                raise

        final_train_dir = export_dir / "train_wavs"
        summary: dict[str, Any] = {
            "task_id": task_id,
            "task_name": manifest.get("name", task_id),
            "exported_at": now_iso(),
            "export_dir": str(export_dir),
            "train_wavs_dir": str(final_train_dir),
            "config": cfg,
            "train_summary": plan["train_summary"],
            "health_checks": health_checks,
            "bandwidth_distribution": bw_dist,
            "recommended_sample_rate": rec_sr,
            "processing_logs": processing_logs,
            "file_mapping": file_mapping,
        }

        summary_path = export_dir / "export_summary.json"
        tmp_summary = export_dir / f".export_summary.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp_summary, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        tmp_summary.replace(summary_path)
        return summary
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
