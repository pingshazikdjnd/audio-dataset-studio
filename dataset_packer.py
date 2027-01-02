"""
Dataset Health Dashboard, Stratified Sampler & Pack Exporter (non-destructive).

Supports dual data sources:
1. Active review task pool (manifest.json human labels: A_主力 / B_备选 / C_干净高音)
2. Existing exported package summary (exports/*/export_summary.json -> lossless WAV reuse)

Zero mutation to manifest.json, project.json, or original audio files.
Outputs always land in a new timestamped directory: exports/<prefix>_pack_<YYYYMMDD_HHMMSS>/
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
import threading
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from audio_analyzer import (
    hz_to_midi,
    hz_to_note_name,
    midi_to_hz,
    natural_sort_key,
)
from exporter import _export_single_wav
from storage import (
    EXPORTS_DIR,
    ensure_workspace_dirs,
    list_tasks,
    load_manifest,
    now_iso,
    resolve_safe_clip_path,
    sanitize_task_id,
)

ALLOWED_PACKER_LABELS = ("A_主力", "B_备选", "C_干净高音")
TRAIN_PACKS_DIR = EXPORTS_DIR / "train_packs"

_CUSTOM_PACK_ROOTS_LOCK = threading.RLock()
_CUSTOM_PACK_ROOTS: set[Path] = set()


def get_registered_pack_roots() -> list[Path]:
    with _CUSTOM_PACK_ROOTS_LOCK:
        return [TRAIN_PACKS_DIR.resolve(), *sorted(_CUSTOM_PACK_ROOTS)]


def _register_pack_root(p: Path) -> None:
    with _CUSTOM_PACK_ROOTS_LOCK:
        _CUSTOM_PACK_ROOTS.add(p.resolve())

# 5 refined bandwidth buckets:
# Notice that (<=11.5k + 11.5~14k) == (<= 14 kHz) and (15~16k + >16k) == (>= 15 kHz)
BW_BINS_5: tuple[tuple[str, str], ...] = (
    ("le_11_5k", "<= 11.5 kHz"),
    ("11_5k_14k", "11.5 ~ 14 kHz"),
    ("14k_15k", "14 ~ 15 kHz"),
    ("15k_16k", "15 ~ 16 kHz"),
    ("gt_16k", "> 16 kHz"),
)

FIXED_F0_ZONES: tuple[tuple[str, str], ...] = (
    ("low", "低音 (<250 Hz)"),
    ("mid_low", "中低音 (250~315 Hz)"),
    ("mid_high", "中高音 (315~370 Hz)"),
    ("high", "高音 (>370 Hz)"),
)

_SUMMARY_CACHE_LOCK = threading.RLock()
# key: resolved_path_str -> (mtime_ns, size, parsed_records, source_meta, warnings)
_SUMMARY_CACHE: dict[str, tuple[int, int, list[dict[str, Any]], dict[str, Any], list[str]]] = {}


def bw_bin_5_key(hf_cutoff_hz: float) -> str:
    if hf_cutoff_hz <= 11500.0:
        return "le_11_5k"
    if hf_cutoff_hz <= 14000.0:
        return "11_5k_14k"
    if hf_cutoff_hz < 15000.0:
        return "14k_15k"
    if hf_cutoff_hz <= 16000.0:
        return "15k_16k"
    return "gt_16k"


def _bw_bin_label(key: str) -> str:
    for k, lbl in BW_BINS_5:
        if k == key:
            return lbl
    return key


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _sanitize_ascii_token(raw: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_-")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:max_len]


def _compact_fallback_prefix(source_meta: dict[str, Any]) -> str:
    # 1) Prefer ASCII token inside human task_name if present (e.g. "speaker_live")
    name_ascii = _sanitize_ascii_token(str(source_meta.get("task_name") or ""), max_len=28)
    if name_ascii and re.search(r"[a-zA-Z]", name_ascii):
        return name_ascii
    # 2) Compact auto-generated task_YYYYMMDD_HHMMSS -> tMMDD_HHMM to avoid clumsy double timestamps
    tid = str(source_meta.get("task_id") or "").strip()
    m = re.match(r"^task_\d{4}(\d{4})_(\d{4})\d{2}$", tid)
    if m:
        return f"t{m.group(1)}_{m.group(2)}"
    return _sanitize_ascii_token(tid, max_len=28) or "dataset"


def _extract_sr_tag(rec_sr: dict[str, Any] | None) -> str:
    rec = str((rec_sr or {}).get("recommended") or "")
    if rec.startswith("48k"):
        return "48k"
    if rec.startswith("40k"):
        return "40k"
    if rec.startswith("32k"):
        return "32k"
    return ""


def build_pack_output_plan(
    cfg: dict[str, Any],
    source_meta: dict[str, Any],
    selected_duration_min: float = 0.0,
    recommended_sr: dict[str, Any] | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """
    Build cloud-safe ASCII folder & ZIP naming plan using ACTUAL exported duration:
      <prefix>[_<sr>]_<bw>_<actual_dur>_s<seed>_<MMDD_HHMM>
    Default output directory: exports/train_packs/ (cleanly separated from raw exports/).
    """
    flt = cfg["filters"]
    smp = cfg["sampling"]

    raw_out = str(smp.get("output_dir") or "").strip().strip('"').strip("'")
    if raw_out:
        output_root = Path(raw_out).expanduser().resolve()
        is_custom_dir = True
    else:
        output_root = TRAIN_PACKS_DIR.resolve()
        is_custom_dir = False

    custom_prefix = _sanitize_ascii_token(str(smp.get("pack_prefix") or smp.get("pack_name_suffix") or ""), max_len=36)
    prefix = custom_prefix or _compact_fallback_prefix(source_meta)

    sr_tag = _extract_sr_tag(recommended_sr)

    min_hf = float(flt.get("min_hf_cutoff_hz") or 0.0)
    min_hf_exc = bool(flt.get("min_hf_exclusive", False))
    if min_hf <= 0.0:
        bw_tag = "allbw"
    elif abs(min_hf % 1000.0) < 1e-6:
        k_val = int(round(min_hf / 1000.0))
        bw_tag = f"gt{k_val}k" if min_hf_exc else f"{k_val}k"
    else:
        hz_val = int(round(min_hf))
        bw_tag = f"gt{hz_val}hz" if min_hf_exc else f"{hz_val}hz"

    # Always use ACTUAL exported duration (never the unreached target_minutes cap!)
    actual_min = max(0.0, float(selected_duration_min or 0.0))
    if actual_min <= 0.0:
        dur_tag = "0m"
    elif actual_min < 10.0 and abs(actual_min - round(actual_min)) >= 0.05:
        dur_tag = f"{actual_min:.1f}".replace(".", "p") + "m"
    else:
        dur_tag = f"{int(round(actual_min))}m"

    seed = int(smp.get("seed", 42))
    ts = (now_dt or datetime.now()).strftime("%m%d_%H%M")
    parts = [prefix]
    if sr_tag and sr_tag not in prefix.lower():
        parts.append(sr_tag)
    parts.extend([bw_tag, dur_tag, f"s{seed}", ts])
    base_name = "_".join(parts)

    pack_name = base_name
    suffix_idx = 2
    while (output_root / pack_name).exists() or (output_root / f"{pack_name}.zip").exists():
        pack_name = f"{base_name}_{suffix_idx}"
        suffix_idx += 1

    create_zip = bool(smp.get("create_zip", True))
    pack_dir = output_root / pack_name
    zip_path = (output_root / f"{pack_name}.zip") if create_zip else None

    return {
        "output_root": str(output_root),
        "default_output_root": str(TRAIN_PACKS_DIR.resolve()),
        "is_custom_dir": is_custom_dir,
        "pack_name": pack_name,
        "pack_dir": str(pack_dir),
        "zip_path": str(zip_path) if zip_path else "",
    }


# ---------------------------------------------------------------------------
# Dual-Source Discovery & Loading
# ---------------------------------------------------------------------------


def list_packer_sources() -> dict[str, Any]:
    """Return available task pools, existing export_summary.json files, and pack history."""
    ensure_workspace_dirs()

    # 1) Tasks with per-label approved counts
    task_entries: list[dict[str, Any]] = []
    for t in list_tasks():
        tid = t["task_id"]
        label_counts = {lbl: 0 for lbl in ALLOWED_PACKER_LABELS}
        label_durs = {lbl: 0.0 for lbl in ALLOWED_PACKER_LABELS}
        try:
            manifest = load_manifest(tid)
            for it in manifest.get("items", {}).values():
                hl = it.get("human_label")
                if hl in label_counts:
                    dur = _safe_float(it.get("duration_sec")) or 0.0
                    if dur > 0.0:
                        label_counts[hl] += 1
                        label_durs[hl] += dur
        except Exception:
            pass
        approved_count = sum(label_counts.values())
        approved_dur = sum(label_durs.values())
        task_entries.append(
            {
                "task_id": tid,
                "name": t.get("name", tid),
                "approved_count": approved_count,
                "approved_duration_min": round(approved_dur / 60.0, 2),
                "label_counts": label_counts,
                "label_duration_min": {k: round(v / 60.0, 2) for k, v in label_durs.items()},
            }
        )

    # 2) Existing export_summary.json under exports/ & pack_summary.json under exports/train_packs/ (+ legacy exports/)
    export_summaries: list[dict[str, Any]] = []
    pack_history: list[dict[str, Any]] = []
    seen_pack_dirs: set[str] = set()

    def _collect_pack_summary(entry: Path) -> None:
        ps_path = entry / "pack_summary.json"
        if not ps_path.is_file():
            return
        resolved_dir = str(entry.resolve())
        if resolved_dir in seen_pack_dirs:
            return
        seen_pack_dirs.add(resolved_dir)
        try:
            with open(ps_path, "r", encoding="utf-8") as fh:
                pdata = json.load(fh)
            if not isinstance(pdata, dict):
                return
            src_meta = pdata.get("source_meta") if isinstance(pdata.get("source_meta"), dict) else {}
            cfg_meta = pdata.get("config") if isinstance(pdata.get("config"), dict) else {}
            smp_meta = cfg_meta.get("sampling") if isinstance(cfg_meta.get("sampling"), dict) else {}
            sel_meta = pdata.get("selected_train_summary") if isinstance(pdata.get("selected_train_summary"), dict) else {}
            ov_meta = sel_meta.get("overview") if isinstance(sel_meta.get("overview"), dict) else {}
            val_meta = pdata.get("val_summary") if isinstance(pdata.get("val_summary"), dict) else {}
            sr_meta = sel_meta.get("recommended_sample_rate") if isinstance(sel_meta.get("recommended_sample_rate"), dict) else {}
            pack_history.append(
                {
                    "pack_dir": pdata.get("pack_dir", resolved_dir),
                    "dir_name": entry.name,
                    "created_at": pdata.get("created_at", ""),
                    "source_label": src_meta.get("label", ""),
                    "sampling_mode": cfg_meta.get("sampling_mode", smp_meta.get("sampling_mode", "")),
                    "seed": smp_meta.get("seed", cfg_meta.get("seed", 42)),
                    "train_count": ov_meta.get("count", 0),
                    "train_duration_min": ov_meta.get("total_duration_min", 0.0),
                    "val_count": val_meta.get("count", 0),
                    "zip_path": pdata.get("zip_path") or "",
                    "recommended_sample_rate": sr_meta.get("recommended", ""),
                }
            )
        except Exception:
            pass

    if TRAIN_PACKS_DIR.is_dir():
        try:
            for entry in sorted(TRAIN_PACKS_DIR.iterdir(), key=lambda p: p.name, reverse=True):
                if entry.is_dir() and not entry.name.startswith(".tmp_"):
                    _collect_pack_summary(entry)
        except OSError:
            pass

    with _CUSTOM_PACK_ROOTS_LOCK:
        extra_roots = list(_CUSTOM_PACK_ROOTS)
    for root in extra_roots:
        try:
            if root.is_dir() and root != TRAIN_PACKS_DIR.resolve():
                for entry in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
                    if entry.is_dir() and not entry.name.startswith(".tmp_"):
                        _collect_pack_summary(entry)
        except OSError:
            pass

    try:
        export_entries = sorted(EXPORTS_DIR.iterdir(), key=lambda p: p.name, reverse=True)
    except OSError:
        export_entries = []
    for entry in export_entries:
        if not entry.is_dir() or entry.name.startswith(".tmp_"):
            continue
        es_path = entry / "export_summary.json"
        if es_path.is_file():
            try:
                with open(es_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                ts = data.get("train_summary") or {}
                fm = data.get("file_mapping") or []
                cfg = data.get("config") or {}
                export_summaries.append(
                    {
                        "path": str(es_path.resolve()),
                        "dir_name": entry.name,
                        "task_id": data.get("task_id", ""),
                        "task_name": data.get("task_name", entry.name),
                        "exported_at": data.get("exported_at", ""),
                        "count": int(ts.get("count") or len(fm)),
                        "total_duration_min": round(float(ts.get("total_duration_min") or 0.0), 2),
                        "loudness_aligned": bool(cfg.get("enable_loudness_norm", True)),
                    }
                )
            except Exception:
                continue
        _collect_pack_summary(entry)

    pack_history.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)

    return {
        "default_pack_dir": str(TRAIN_PACKS_DIR.resolve()),
        "tasks": task_entries,
        "export_summaries": export_summaries[:50],
        "pack_history": pack_history[:30],
    }


def _load_export_summary_records(
    summary_path_raw: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    raw = (summary_path_raw or "").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("请选择或输入 export_summary.json 文件路径。")
    summary_path = Path(raw).expanduser().resolve()
    if summary_path.is_dir():
        candidate = summary_path / "export_summary.json"
        if candidate.is_file():
            summary_path = candidate
    if not summary_path.is_file():
        raise FileNotFoundError(f"找不到导出摘要文件: {summary_path}")
    if summary_path.suffix.lower() != ".json":
        raise ValueError(f"仅支持读取 .json 摘要文件: {summary_path.name}")

    st = summary_path.stat()
    cache_key = str(summary_path)
    with _SUMMARY_CACHE_LOCK:
        cached = _SUMMARY_CACHE.get(cache_key)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return [dict(r) for r in cached[2]], dict(cached[3]), list(cached[4])

    with open(summary_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict) or not isinstance(data.get("file_mapping"), list):
        raise ValueError("该 JSON 文件缺少有效的 file_mapping 列表，不是标准的 export_summary.json。")

    base_dir = summary_path.parent.resolve()
    alt_dir_str = str(data.get("export_dir") or "").strip()
    alt_dir: Path | None = None
    if alt_dir_str:
        try:
            cand_alt = Path(alt_dir_str).resolve()
            if cand_alt.is_dir() and cand_alt != base_dir and (cand_alt / "train_wavs").is_dir():
                alt_dir = cand_alt
        except Exception:
            alt_dir = None

    cfg = data.get("config")
    if isinstance(cfg, dict) and "enable_loudness_norm" in cfg:
        already_aligned = bool(cfg["enable_loudness_norm"])
    else:
        already_aligned = any(
            isinstance(e, dict) and (e.get("lufs_before") is not None or "gain_applied_db" in e)
            for e in data["file_mapping"][:10]
        )

    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    missing_count = 0

    for idx, entry in enumerate(data["file_mapping"]):
        if not isinstance(entry, dict):
            continue
        dur = _safe_float(entry.get("duration_sec"))
        if dur is None or dur <= 0.0:
            continue
        exp_rel_raw = str(entry.get("exported_path") or "").strip()
        exp_rel = exp_rel_raw.replace("\\", "/")
        if not exp_rel:
            continue
        rel_p_obj = Path(exp_rel)
        if rel_p_obj.is_absolute() or ".." in rel_p_obj.parts or exp_rel.startswith("/"):
            missing_count += 1
            if missing_count <= 5:
                warnings.append(f"导出包路径越界，已拒绝加载: {exp_rel_raw}")
            continue
        # Resolve safely relative to summary directory first (must stay inside base_dir/alt_dir and be .wav)
        wav_path = (base_dir / exp_rel).resolve()
        if not wav_path.is_relative_to(base_dir) or wav_path.suffix.lower() != ".wav" or not wav_path.is_file():
            wav_path_alt: Path | None = None
            if alt_dir is not None:
                cand = (alt_dir / exp_rel).resolve()
                if cand.is_relative_to(alt_dir) and cand.suffix.lower() == ".wav" and cand.is_file():
                    wav_path_alt = cand
            if wav_path_alt is None:
                missing_count += 1
                if missing_count <= 5:
                    warnings.append(f"导出包中缺失音频文件或路径非法，已跳过: {exp_rel_raw}")
                continue
            wav_path = wav_path_alt

        song_group = str(entry.get("song_group") or "default").strip() or "default"
        hf = _safe_float(entry.get("hf_cutoff_hz"))
        f0 = _safe_float(entry.get("median_f0_hz"))
        lufs_before = _safe_float(entry.get("lufs_before"))

        records.append(
            {
                "uid": f"exp::{idx}::{exp_rel}",
                "abs_path": str(wav_path),
                "exported_path": exp_rel,
                "source_rel_path": str(entry.get("source_rel_path") or exp_rel),
                "song_group": song_group,
                "duration_sec": round(dur, 4),
                "hf_cutoff_hz": hf,
                "median_f0_hz": f0,
                "lufs_before": lufs_before,
                "peak_dbfs": None,
                "role": str(entry.get("role") or "main"),
                "already_aligned": already_aligned,
            }
        )

    if missing_count > 5:
        warnings.append(f"共缺失 {missing_count} 个音频文件，其余 {len(records)} 条可正常分析。")

    task_id = sanitize_task_id(str(data.get("task_id") or summary_path.parent.name)) or "dataset"
    source_meta = {
        "source_type": "export_summary",
        "summary_path": str(summary_path),
        "dir_name": summary_path.parent.name,
        "task_id": task_id,
        "task_name": str(data.get("task_name") or task_id),
        "exported_at": str(data.get("exported_at") or ""),
        "already_aligned": already_aligned,
        "label": f"导出包：{summary_path.parent.name}",
    }

    with _SUMMARY_CACHE_LOCK:
        if len(_SUMMARY_CACHE) >= 32:
            _SUMMARY_CACHE.clear()
        _SUMMARY_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, records, source_meta, warnings)

    return [dict(r) for r in records], dict(source_meta), list(warnings)


def _load_task_pool_records(
    task_id: str,
    labels: list[str] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    if not task_id:
        raise ValueError("请先选择一个审核任务。")
    manifest = load_manifest(task_id)
    source_dir = manifest["source_dir"]

    if labels is None:
        selected_labels = list(ALLOWED_PACKER_LABELS)
    else:
        selected_labels = [lbl for lbl in labels if lbl in ALLOWED_PACKER_LABELS]
        if not selected_labels:
            raise ValueError("请至少选择一个已审切片标签（如 A_主力 / B_备选 / C_干净高音）。")
    selected_set = set(selected_labels)

    source_root = Path(source_dir).expanduser().resolve()
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    missing_count = 0

    for rel_path in sorted(manifest.get("items", {}).keys(), key=natural_sort_key):
        it = manifest["items"][rel_path]
        hl = it.get("human_label")
        if hl not in selected_set:
            continue
        dur = _safe_float(it.get("duration_sec"))
        if dur is None or dur <= 0.0:
            continue
        try:
            abs_p = (source_root / rel_path).resolve()
            if not abs_p.is_relative_to(source_root) or not abs_p.is_file():
                raise FileNotFoundError(rel_path)
        except Exception:
            missing_count += 1
            if missing_count <= 5:
                warnings.append(f"跳过缺失或不可访问切片: {rel_path}")
            continue

        song_group = str(it.get("song_group") or "default").strip() or "default"
        records.append(
            {
                "uid": f"task::{rel_path}",
                "abs_path": str(abs_p),
                "exported_path": None,
                "source_rel_path": rel_path,
                "song_group": song_group,
                "duration_sec": round(dur, 4),
                "hf_cutoff_hz": _safe_float(it.get("hf_cutoff_hz")),
                "median_f0_hz": _safe_float(it.get("median_f0_hz")),
                "lufs_before": _safe_float(it.get("lufs_before")),
                "peak_dbfs": _safe_float(it.get("peak_dbfs")),
                "role": hl,
                "already_aligned": False,
            }
        )

    if missing_count > 5:
        warnings.append(f"共有 {missing_count} 个原切片缺失或不可访问，已跳过。")

    source_meta = {
        "source_type": "task",
        "task_id": manifest["task_id"],
        "task_name": manifest.get("name", manifest["task_id"]),
        "labels": selected_labels,
        "already_aligned": False,
        "label": f"审核任务：{manifest.get('name', manifest['task_id'])} ({'+'.join(selected_labels)})",
    }
    return records, source_meta, warnings


def load_source_records(source_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    src_type = str(source_cfg.get("source_type") or "task").strip()
    if src_type == "export_summary":
        return _load_export_summary_records(str(source_cfg.get("summary_path") or ""))
    return _load_task_pool_records(
        str(source_cfg.get("task_id") or ""),
        source_cfg.get("labels"),
    )


# ---------------------------------------------------------------------------
# Normalization of Filter & Sampling Configurations
# ---------------------------------------------------------------------------


def normalize_packer_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw or {}
    source_raw = raw.get("source") or {}
    filters_raw = raw.get("filters") or {}
    sampling_raw = raw.get("sampling") or {}
    zone_raw = sampling_raw.get("zone_policies") or {}

    src_type = str(source_raw.get("source_type") or "task").strip()
    if src_type not in ("task", "export_summary"):
        src_type = "task"
    raw_labels = source_raw.get("labels")
    if isinstance(raw_labels, list):
        labels = [str(x) for x in raw_labels if str(x) in ALLOWED_PACKER_LABELS]
    else:
        labels = ["A_主力", "C_干净高音"]

    min_hf = max(0.0, float(_safe_float(filters_raw.get("min_hf_cutoff_hz")) or 0.0))
    min_hf_exclusive = bool(filters_raw.get("min_hf_exclusive", False))
    enable_dur = bool(filters_raw.get("enable_duration_filter", False))
    min_dur = max(0.0, float(_safe_float(filters_raw.get("min_duration_sec")) or 0.0))
    max_dur_val = _safe_float(filters_raw.get("max_duration_sec"))
    max_dur = max(0.0, float(max_dur_val)) if max_dur_val is not None else 0.0
    if enable_dur and max_dur > 0.0 and min_dur > max_dur:
        min_dur, max_dur = max_dur, min_dur
    excluded_songs = sorted(
        {str(s).strip() for s in (filters_raw.get("excluded_song_groups") or []) if str(s).strip()},
        key=natural_sort_key,
    )

    f0_bin_mode = str(sampling_raw.get("f0_bin_mode") or "fixed").strip()
    if f0_bin_mode not in ("fixed", "adaptive"):
        f0_bin_mode = "fixed"

    sampling_mode = str(sampling_raw.get("sampling_mode") or "balanced_custom").strip()
    if sampling_mode not in ("balanced_custom", "proportional", "full"):
        sampling_mode = "balanced_custom"

    unlimited_duration = bool(sampling_raw.get("unlimited_duration", False))
    if sampling_mode == "full":
        unlimited_duration = True

    tm_raw = _safe_float(sampling_raw.get("target_minutes"))
    target_minutes = max(0.5, min(600.0, 50.0 if tm_raw is None else float(tm_raw)))
    try:
        seed = max(0, min(999_999_999, int(sampling_raw.get("seed", 42))))
    except (TypeError, ValueError):
        seed = 42

    def _opt_pct(val: Any) -> float | None:
        v = _safe_float(val)
        if v is None or v <= 0.0:
            return None
        return round(min(100.0, v), 2)

    high_max_raw = _safe_float(zone_raw.get("high_max_pct"))
    high_max_pct = 20.0 if high_max_raw is None else round(max(0.0, min(100.0, high_max_raw)), 2)

    zone_policies = {
        "low_keep_all": bool(zone_raw.get("low_keep_all", True)),
        "low_max_pct": _opt_pct(zone_raw.get("low_max_pct")),
        "mid_low_max_pct": _opt_pct(zone_raw.get("mid_low_max_pct")),
        "mid_high_max_pct": _opt_pct(zone_raw.get("mid_high_max_pct")),
        "mid_max_pct": _opt_pct(zone_raw.get("mid_max_pct")),
        "high_keep_all": bool(zone_raw.get("high_keep_all", False)),
        "high_max_pct": high_max_pct,
    }

    enable_val = bool(sampling_raw.get("enable_val_holdout", True))
    try:
        val_count = max(0, min(30, int(sampling_raw.get("val_count", 3))))
    except (TypeError, ValueError):
        val_count = 3

    create_zip = bool(sampling_raw.get("create_zip", True))
    pack_prefix = _sanitize_ascii_token(
        str(sampling_raw.get("pack_prefix") or sampling_raw.get("pack_name_suffix") or ""),
        max_len=36,
    )
    output_dir = str(sampling_raw.get("output_dir") or "").strip().strip('"').strip("'")

    return {
        "source": {
            "source_type": src_type,
            "task_id": str(source_raw.get("task_id") or "").strip(),
            "labels": labels,
            "summary_path": str(source_raw.get("summary_path") or "").strip(),
        },
        "filters": {
            "min_hf_cutoff_hz": min_hf,
            "min_hf_exclusive": min_hf_exclusive,
            "enable_duration_filter": enable_dur,
            "min_duration_sec": min_dur,
            "max_duration_sec": max_dur,
            "excluded_song_groups": excluded_songs,
        },
        "sampling": {
            "f0_bin_mode": f0_bin_mode,
            "sampling_mode": sampling_mode,
            "unlimited_duration": unlimited_duration,
            "target_minutes": target_minutes,
            "seed": seed,
            "zone_policies": zone_policies,
            "enable_val_holdout": enable_val,
            "val_count": val_count,
            "create_zip": create_zip,
            "pack_prefix": pack_prefix,
            "output_dir": output_dir,
        },
    }


# ---------------------------------------------------------------------------
# Filtering & F0 Bin Assignment
# ---------------------------------------------------------------------------


def _passes_non_song_filters(rec: dict[str, Any], flt: dict[str, Any]) -> bool:
    min_hf = float(flt["min_hf_cutoff_hz"])
    if min_hf > 0.0:
        hf = rec.get("hf_cutoff_hz")
        if hf is None:
            return False
        if flt.get("min_hf_exclusive"):
            if float(hf) <= min_hf:
                return False
        else:
            if float(hf) < min_hf:
                return False

    if flt.get("enable_duration_filter"):
        dur = float(rec.get("duration_sec") or 0.0)
        min_d = float(flt.get("min_duration_sec") or 0.0)
        max_d = float(flt.get("max_duration_sec") or 0.0)
        if min_d > 0.0 and dur < min_d:
            return False
        if max_d > 0.0 and dur > max_d:
            return False
    return True


def filter_records(
    records: list[dict[str, Any]],
    flt: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Returns:
      - pass_non_song: records passing bandwidth & duration filters (before song checkboxes)
      - filtered: records passing ALL filters including song checkboxes
    """
    excluded = set(flt.get("excluded_song_groups") or [])
    pass_non_song: list[dict[str, Any]] = []
    filtered: list[dict[str, Any]] = []
    for rec in records:
        if not _passes_non_song_filters(rec, flt):
            continue
        pass_non_song.append(rec)
        if rec["song_group"] not in excluded:
            filtered.append(rec)
    return pass_non_song, filtered


def compute_f0_bin_spec(
    records: list[dict[str, Any]],
    f0_bin_mode: str,
) -> dict[str, Any]:
    """Build F0 bin definitions (either fixed 4-band or adaptive M-4 / [M-4,M+4] / M+4)."""
    f0_vals = [float(r["median_f0_hz"]) for r in records if r.get("median_f0_hz") and float(r["median_f0_hz"]) > 0.0]
    if f0_vals:
        med_hz = float(np.median(np.asarray(f0_vals, dtype=np.float64)))
        med_midi = float(hz_to_midi(med_hz))
        low_hz = float(midi_to_hz(med_midi - 4.0))
        high_hz = float(midi_to_hz(med_midi + 4.0))
    else:
        med_hz = 0.0
        med_midi = 0.0
        low_hz = 250.0
        high_hz = 370.0

    adaptive_bounds = {
        "median_hz": round(med_hz, 2),
        "median_note": hz_to_note_name(med_hz),
        "median_midi": round(med_midi, 2),
        "low_hz": round(low_hz, 2),
        "low_note": hz_to_note_name(low_hz),
        "high_hz": round(high_hz, 2),
        "high_note": hz_to_note_name(high_hz),
    }

    if f0_bin_mode == "adaptive":
        zones = [
            ("low", f"偏低 (< M-4 · <{low_hz:.0f} Hz / {hz_to_note_name(low_hz)})"),
            ("mid", f"中音核心 ([M-4, M+4] · {low_hz:.0f}~{high_hz:.0f} Hz)"),
            ("high", f"偏高 (> M+4 · >{high_hz:.0f} Hz / {hz_to_note_name(high_hz)})"),
        ]
    else:
        zones = list(FIXED_F0_ZONES)

    return {
        "mode": f0_bin_mode,
        "zones": zones,
        "adaptive_bounds": adaptive_bounds,
    }


def classify_f0_zone(f0_hz: float | None, bin_spec: dict[str, Any]) -> str:
    mode = bin_spec["mode"]
    if f0_hz is None or f0_hz <= 0.0:
        return "mid" if mode == "adaptive" else "mid_low"
    if mode == "adaptive":
        ab = bin_spec["adaptive_bounds"]
        if f0_hz < ab["low_hz"]:
            return "low"
        if f0_hz > ab["high_hz"]:
            return "high"
        return "mid"
    if f0_hz < 250.0:
        return "low"
    if f0_hz < 315.0:
        return "mid_low"
    if f0_hz <= 370.0:
        return "mid_high"
    return "high"


# ---------------------------------------------------------------------------
# Comprehensive Pool Analytics & Upgraded Health Checks
# ---------------------------------------------------------------------------


def compute_pool_analytics(
    records: list[dict[str, Any]],
    f0_bin_mode: str = "fixed",
    bin_spec_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compute complete dashboard metrics for a clip pool:
    - Core overview KPIs
    - 5-bin HF bandwidth distribution + per-song aggregated bandwidth view
    - F0 pitch statistics (median/P5/P10/P90/P95/min/max) + fixed/adaptive bin bars
    - Recommended sample rate (32k / 40k / 48k, with explicit >=95% <17k no-48k alert)
    - Upgraded non-blocking health checks (including bimodal conflict alert)
    """
    count = len(records)
    total_dur = sum(float(r["duration_sec"]) for r in records)
    avg_dur = (total_dur / count) if count > 0 else 0.0

    # Short clips (< 2.0s)
    short_count = 0
    short_dur = 0.0
    song_durs: dict[str, float] = defaultdict(float)
    song_counts: dict[str, int] = defaultdict(int)
    song_hfs: dict[str, list[float]] = defaultdict(list)

    for r in records:
        dur = float(r["duration_sec"])
        sg = r["song_group"]
        song_durs[sg] += dur
        song_counts[sg] += 1
        if r.get("hf_cutoff_hz") is not None:
            song_hfs[sg].append(float(r["hf_cutoff_hz"]))
        if dur < 2.0:
            short_count += 1
            short_dur += dur

    song_count = len(song_durs)
    if song_durs and total_dur > 0.0:
        top_sg, top_dur = max(song_durs.items(), key=lambda kv: kv[1])
        top_song = {
            "song_group": top_sg,
            "count": song_counts[top_sg],
            "duration_sec": round(top_dur, 2),
            "duration_min": round(top_dur / 60.0, 2),
            "ratio": round(top_dur / total_dur, 4),
        }
    else:
        top_song = {
            "song_group": "--",
            "count": 0,
            "duration_sec": 0.0,
            "duration_min": 0.0,
            "ratio": 0.0,
        }

    overview = {
        "count": count,
        "total_duration_sec": round(total_dur, 2),
        "total_duration_min": round(total_dur / 60.0, 2),
        "song_count": song_count,
        "top_song": top_song,
        "avg_duration_sec": round(avg_dur, 2),
        "short_clips": {
            "count": short_count,
            "count_ratio": round(short_count / count, 4) if count > 0 else 0.0,
            "duration_sec": round(short_dur, 2),
            "duration_min": round(short_dur / 60.0, 2),
            "duration_ratio": round(short_dur / total_dur, 4) if total_dur > 0.0 else 0.0,
        },
    }

    # --- 5-bin Bandwidth Distribution ---
    bw_bins: list[dict[str, Any]] = [
        {"key": k, "label": lbl, "count": 0, "duration_sec": 0.0, "duration_min": 0.0, "ratio": 0.0, "count_ratio": 0.0}
        for k, lbl in BW_BINS_5
    ]
    bw_map = {b["key"]: b for b in bw_bins}
    hf_measured_vals: list[float] = []
    bw_measured_dur = 0.0
    le_14k_dur = 0.0
    ge_15k_dur = 0.0
    gt_16k_dur = 0.0
    lt_17k_cnt = 0
    lt_17k_dur = 0.0

    for r in records:
        hf = r.get("hf_cutoff_hz")
        if hf is None:
            continue
        hf_val = float(hf)
        dur = float(r["duration_sec"])
        hf_measured_vals.append(hf_val)
        bw_measured_dur += dur
        bk = bw_bin_5_key(hf_val)
        bw_map[bk]["count"] += 1
        bw_map[bk]["duration_sec"] += dur
        if hf_val <= 14000.0:
            le_14k_dur += dur
        if hf_val >= 15000.0:
            ge_15k_dur += dur
        if hf_val > 16000.0:
            gt_16k_dur += dur
        if hf_val < 17000.0:
            lt_17k_cnt += 1
            lt_17k_dur += dur

    bw_measured_cnt = len(hf_measured_vals)
    for b in bw_bins:
        b["duration_sec"] = round(b["duration_sec"], 2)
        b["duration_min"] = round(b["duration_sec"] / 60.0, 2)
        b["ratio"] = round(b["duration_sec"] / bw_measured_dur, 4) if bw_measured_dur > 0.0 else 0.0
        b["count_ratio"] = round(b["count"] / bw_measured_cnt, 4) if bw_measured_cnt > 0 else 0.0

    le_14k_ratio = (le_14k_dur / bw_measured_dur) if bw_measured_dur > 0.0 else 0.0
    ge_15k_ratio = (ge_15k_dur / bw_measured_dur) if bw_measured_dur > 0.0 else 0.0
    gt_16k_ratio = (gt_16k_dur / bw_measured_dur) if bw_measured_dur > 0.0 else 0.0
    lt_17k_cnt_ratio = (lt_17k_cnt / bw_measured_cnt) if bw_measured_cnt > 0 else 0.0
    lt_17k_dur_ratio = (lt_17k_dur / bw_measured_dur) if bw_measured_dur > 0.0 else 0.0

    if hf_measured_vals:
        hf_arr = np.asarray(hf_measured_vals, dtype=np.float64)
        bw_median_hz = round(float(np.median(hf_arr)), 1)
        bw_p95_hz = round(float(np.percentile(hf_arr, 95)), 1)
        bw_max_hz = round(float(np.max(hf_arr)), 1)
    else:
        bw_median_hz = 0.0
        bw_p95_hz = 0.0
        bw_max_hz = 0.0

    # Per-song aggregated bandwidth view
    song_bw_tiers: dict[str, dict[str, Any]] = {
        k: {"key": k, "label": lbl, "song_count": 0, "duration_sec": 0.0, "duration_min": 0.0}
        for k, lbl in BW_BINS_5
    }
    song_bw_rows: list[dict[str, Any]] = []
    for sg in sorted(song_durs.keys(), key=natural_sort_key):
        hfs = song_hfs.get(sg) or []
        if hfs:
            arr = np.asarray(hfs, dtype=np.float64)
            med_hf = round(float(np.median(arr)), 1)
            min_hf_s = round(float(np.min(arr)), 1)
            max_hf_s = round(float(np.max(arr)), 1)
            tk = bw_bin_5_key(med_hf)
            song_bw_tiers[tk]["song_count"] += 1
            song_bw_tiers[tk]["duration_sec"] += song_durs[sg]
            is_locked_low = (med_hf <= 14000.0) and ((max_hf_s - min_hf_s) <= 1500.0 or max_hf_s <= 14500.0)
        else:
            med_hf = None
            min_hf_s = None
            max_hf_s = None
            tk = "unknown"
            is_locked_low = False
        song_bw_rows.append(
            {
                "song_group": sg,
                "count": song_counts[sg],
                "duration_sec": round(song_durs[sg], 2),
                "duration_min": round(song_durs[sg] / 60.0, 2),
                "median_hf_hz": med_hf,
                "min_hf_hz": min_hf_s,
                "max_hf_hz": max_hf_s,
                "tier_key": tk,
                "tier_label": _bw_bin_label(tk) if tk != "unknown" else "未测",
                "is_locked_low": is_locked_low,
            }
        )
    # Sort ascending by median_hf_hz so low-bandwidth locked songs are immediately visible
    song_bw_rows.sort(
        key=lambda x: (
            999999.0 if x["median_hf_hz"] is None else x["median_hf_hz"],
            -x["duration_sec"],
            natural_sort_key(x["song_group"]),
        )
    )
    for t in song_bw_tiers.values():
        t["duration_sec"] = round(t["duration_sec"], 2)
        t["duration_min"] = round(t["duration_sec"] / 60.0, 2)

    bandwidth = {
        "measured_count": bw_measured_cnt,
        "measured_duration_sec": round(bw_measured_dur, 2),
        "median_hf_hz": bw_median_hz,
        "p95_hf_hz": bw_p95_hz,
        "max_hf_hz": bw_max_hz,
        "le_14k_ratio": round(le_14k_ratio, 4),
        "ge_15k_ratio": round(ge_15k_ratio, 4),
        "gt_16k_ratio": round(gt_16k_ratio, 4),
        "lt_17k_count_ratio": round(lt_17k_cnt_ratio, 4),
        "lt_17k_duration_ratio": round(lt_17k_dur_ratio, 4),
        "bins": bw_bins,
        "song_tiers": [song_bw_tiers[k] for k, _ in BW_BINS_5],
        "songs_by_bw": song_bw_rows,
        "locked_low_song_count": sum(1 for s in song_bw_rows if s["is_locked_low"]),
    }

    # --- F0 Pitch Distribution ---
    bin_spec = bin_spec_override or compute_f0_bin_spec(records, f0_bin_mode)
    f0_vals = [float(r["median_f0_hz"]) for r in records if r.get("median_f0_hz") and float(r["median_f0_hz"]) > 0.0]
    if f0_vals:
        f0_arr = np.asarray(f0_vals, dtype=np.float64)
        p5 = float(np.percentile(f0_arr, 5))
        p10 = float(np.percentile(f0_arr, 10))
        med = float(np.median(f0_arr))
        p90 = float(np.percentile(f0_arr, 90))
        p95 = float(np.percentile(f0_arr, 95))
        f0_min = float(np.min(f0_arr))
        f0_max = float(np.max(f0_arr))
    else:
        p5 = p10 = med = p90 = p95 = f0_min = f0_max = 0.0

    f0_bins: list[dict[str, Any]] = [
        {"key": k, "label": lbl, "count": 0, "duration_sec": 0.0, "duration_min": 0.0, "ratio": 0.0, "count_ratio": 0.0}
        for k, lbl in bin_spec["zones"]
    ]
    f0_bin_map = {b["key"]: b for b in f0_bins}
    unmeasured_f0_cnt = 0
    for r in records:
        f0_val = r.get("median_f0_hz")
        if f0_val is None or float(f0_val) <= 0.0:
            unmeasured_f0_cnt += 1
        zk = classify_f0_zone(f0_val, bin_spec)
        f0_bin_map[zk]["count"] += 1
        f0_bin_map[zk]["duration_sec"] += float(r["duration_sec"])

    for b in f0_bins:
        b["duration_sec"] = round(b["duration_sec"], 2)
        b["duration_min"] = round(b["duration_sec"] / 60.0, 2)
        b["ratio"] = round(b["duration_sec"] / total_dur, 4) if total_dur > 0.0 else 0.0
        b["count_ratio"] = round(b["count"] / count, 4) if count > 0 else 0.0

    low_dur = f0_bin_map["low"]["duration_sec"]
    high_dur = f0_bin_map["high"]["duration_sec"]
    mid_dur = (
        f0_bin_map["mid"]["duration_sec"]
        if bin_spec["mode"] == "adaptive"
        else f0_bin_map["mid_low"]["duration_sec"] + f0_bin_map["mid_high"]["duration_sec"]
    )
    three_way = {
        "low_ratio": round(low_dur / total_dur, 4) if total_dur > 0.0 else 0.0,
        "mid_ratio": round(mid_dur / total_dur, 4) if total_dur > 0.0 else 0.0,
        "high_ratio": round(high_dur / total_dur, 4) if total_dur > 0.0 else 0.0,
        "low_min": round(low_dur / 60.0, 2),
        "mid_min": round(mid_dur / 60.0, 2),
        "high_min": round(high_dur / 60.0, 2),
    }

    f0_stats = {
        "mode": bin_spec["mode"],
        "measured_count": len(f0_vals),
        "unmeasured_count": unmeasured_f0_cnt,
        "median_hz": round(med, 2),
        "median_note": hz_to_note_name(med),
        "p5_hz": round(p5, 2),
        "p5_note": hz_to_note_name(p5),
        "p10_hz": round(p10, 2),
        "p10_note": hz_to_note_name(p10),
        "p90_hz": round(p90, 2),
        "p90_note": hz_to_note_name(p90),
        "p95_hz": round(p95, 2),
        "p95_note": hz_to_note_name(p95),
        "min_hz": round(f0_min, 2),
        "min_note": hz_to_note_name(f0_min),
        "max_hz": round(f0_max, 2),
        "max_note": hz_to_note_name(f0_max),
        "adaptive_bounds": bin_spec["adaptive_bounds"],
        "bins": f0_bins,
        "three_way": three_way,
    }

    # --- Sample Rate Recommendation ---
    bimodal = (le_14k_ratio > 0.20) and (ge_15k_ratio > 0.20)
    avoid_48k = bw_measured_cnt > 0 and lt_17k_cnt_ratio >= 0.95
    avoid_48k_reason = (
        f"{lt_17k_cnt_ratio * 100:.1f}% 样本（>= 95%）高频截止低于 17 kHz（P95 = {bw_p95_hz / 1000.0:.2f} kHz），"
        "不建议使用 48k（高频空白区易引入金属嘶声并浪费声码器容量）。"
        if avoid_48k
        else ""
    )

    if bw_measured_cnt == 0:
        rec_sr = {
            "recommended": "暂无样本",
            "avoid_48k": False,
            "avoid_48k_reason": "",
            "reason": "当前过滤后没有可用样本，请放宽过滤条件或切换数据源。",
        }
    elif bimodal:
        rec_sr = {
            "recommended": "32k（或过滤 >=15 kHz 后用 40k）",
            "avoid_48k": avoid_48k,
            "avoid_48k_reason": avoid_48k_reason,
            "reason": (
                f"当前池存在带宽双峰（<=14 kHz 占 {le_14k_ratio * 100:.1f}%，>=15 kHz 占 {ge_15k_ratio * 100:.1f}%）。"
                "若保留全部素材建议训 32k；若想训 40k 强烈建议将带宽下限设为 >= 15000 Hz。"
                + (f" {avoid_48k_reason}" if avoid_48k else "")
            ),
        }
    elif le_14k_ratio >= 0.65 or (ge_15k_ratio < 0.30):
        rec_sr = {
            "recommended": "32k",
            "avoid_48k": True,
            "avoid_48k_reason": avoid_48k_reason or "有效高频主要集中在 15 kHz 以下，不建议使用 48k。",
            "reason": (
                f"<=14 kHz 占比 {le_14k_ratio * 100:.1f}%，>=15 kHz 仅占 {ge_15k_ratio * 100:.1f}%（P95 = {bw_p95_hz / 1000.0:.2f} kHz），"
                "32k 采样率（奈奎斯特 16 kHz）最贴合有效带宽，音质最稳。"
            ),
        }
    elif (not avoid_48k) and bw_p95_hz >= 18000.0 and (1.0 - lt_17k_dur_ratio) >= 0.50:
        rec_sr = {
            "recommended": "48k 或 40k",
            "avoid_48k": False,
            "avoid_48k_reason": "",
            "reason": (
                f"超半数时长高频超过 17 kHz（P95 = {bw_p95_hz / 1000.0:.2f} kHz，最高 {bw_max_hz / 1000.0:.2f} kHz），"
                "可训 48k 保留空气感，或选 40k 兼顾泛化与收敛速度。"
            ),
        }
    else:
        rec_sr = {
            "recommended": "40k",
            "avoid_48k": avoid_48k,
            "avoid_48k_reason": avoid_48k_reason,
            "reason": (
                f">=15 kHz 占比达 {ge_15k_ratio * 100:.1f}%（其中 >16 kHz 占 {gt_16k_ratio * 100:.1f}%，P95 = {bw_p95_hz / 1000.0:.2f} kHz），"
                "高频一致性良好，非常适合 40k 采样率训练。"
                + (f" {avoid_48k_reason}" if avoid_48k else "")
            ),
        }

    # --- Upgraded Non-Blocking Health Checks ---
    health_checks: list[dict[str, Any]] = []
    if count > 0 and total_dur > 0.0:
        # 1) Bandwidth bimodal conflict alert (KEY NEW RULE)
        if bimodal:
            health_checks.append(
                {
                    "code": "bandwidth_bimodal",
                    "severity": "danger",
                    "title": f"带宽双峰冲突警告（<=14 kHz 占 {le_14k_ratio * 100:.1f}%，>=15 kHz 占 {ge_15k_ratio * 100:.1f}%）",
                    "detail": (
                        "40k 混训会导致高频折中发雾，建议将带宽下限设为 >= 15000 Hz 或改训 32k。"
                        f"（当前共检出 {bandwidth['locked_low_song_count']} 首整曲锁定在低带宽的歌曲）"
                    ),
                    "action": "set_min_hf_15000",
                    "action_label": "一键应用 >= 15000 Hz 过滤",
                }
            )

        # 2) Sample rate recommendation / explicit avoid-48k warning
        if avoid_48k:
            health_checks.append(
                {
                    "code": "sample_rate_avoid_48k",
                    "severity": "info",
                    "title": f"采样率建议：{rec_sr['recommended']} · 不建议使用 48k",
                    "detail": rec_sr["reason"],
                    "action": None,
                    "action_label": None,
                }
            )
        else:
            health_checks.append(
                {
                    "code": "sample_rate_advice",
                    "severity": "info",
                    "title": f"采样率推荐：{rec_sr['recommended']}",
                    "detail": rec_sr["reason"],
                    "action": None,
                    "action_label": None,
                }
            )

        # 3) High-pitch ratio alert (> 30%)
        high_ratio = three_way["high_ratio"]
        if high_ratio > 0.30:
            zone_desc = "> 370 Hz" if bin_spec["mode"] == "fixed" else "> M+4 半音"
            health_checks.append(
                {
                    "code": "high_pitch_ratio",
                    "severity": "danger" if high_ratio > 0.40 else "warn",
                    "title": f"高音区（{zone_desc}）时长占比偏高 ({high_ratio * 100:.1f}% > 30%)",
                    "detail": (
                        f"高音区累计 {three_way['high_min']:.2f} 分钟，占比超过 30% 容易导致模型音色偏尖或发实；"
                        "建议在下方「均衡微调模式」将高音占比上限设为 20%。"
                    ),
                    "action": "cap_high_20",
                    "action_label": "一键将高音上限设为 20%",
                }
            )

        # 4) Single song_group dominance (> 35%)
        if top_song["ratio"] > 0.35:
            health_checks.append(
                {
                    "code": "single_song_dominance",
                    "severity": "warn",
                    "title": f"单曲权重偏高：歌曲「{top_song['song_group']}」占 {top_song['ratio'] * 100:.1f}% (> 35%)",
                    "detail": (
                        f"单曲「{top_song['song_group']}」时长 {top_song['duration_min']:.2f} 分钟，存在单曲过拟合风险；"
                        "可在歌曲明细表中临时取消勾选或通过分层抽样均衡各曲权重。"
                    ),
                    "action": None,
                    "action_label": None,
                }
            )

        # 5) Total duration < 6 minutes
        if total_dur < 360.0:
            health_checks.append(
                {
                    "code": "duration_thin",
                    "severity": "warn",
                    "title": f"总时长偏薄（当前 {total_dur / 60.0:.2f} 分钟 < 6 分钟）",
                    "detail": "有效训练时长低于 6 分钟可能影响音色泛化，建议适当放宽前置过滤、勾选 B_备选 / C_干净高音，或继续补审素材。",
                    "action": None,
                    "action_label": None,
                }
            )

    return {
        "overview": overview,
        "bandwidth": bandwidth,
        "f0": f0_stats,
        "recommended_sample_rate": rec_sr,
        "health_checks": health_checks,
    }


def build_song_table(
    raw_records: list[dict[str, Any]],
    pass_non_song: list[dict[str, Any]],
    excluded_song_groups: set[str],
) -> list[dict[str, Any]]:
    """
    Build interactive song detail table covering ALL songs in the raw source pool,
    showing both raw metrics and filtered metrics (so unchecked songs remain toggleable).
    """
    raw_by_sg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_records:
        raw_by_sg[r["song_group"]].append(r)

    pass_by_sg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pass_non_song:
        pass_by_sg[r["song_group"]].append(r)

    rows: list[dict[str, Any]] = []
    for sg in sorted(raw_by_sg.keys(), key=natural_sort_key):
        raw_list = raw_by_sg[sg]
        pass_list = pass_by_sg.get(sg, [])
        metric_src = pass_list if pass_list else raw_list

        hfs = [float(x["hf_cutoff_hz"]) for x in metric_src if x.get("hf_cutoff_hz") is not None]
        f0s = [float(x["median_f0_hz"]) for x in metric_src if x.get("median_f0_hz") and float(x["median_f0_hz"]) > 0.0]
        lufs_vals = [float(x["lufs_before"]) for x in metric_src if x.get("lufs_before") is not None]
        peak_vals = [float(x["peak_dbfs"]) for x in metric_src if x.get("peak_dbfs") is not None]

        med_hf = round(float(np.median(hfs)), 1) if hfs else None
        med_f0 = round(float(np.median(f0s)), 1) if f0s else None
        med_lufs = round(float(np.median(lufs_vals)), 2) if lufs_vals else None
        med_peak = round(float(np.median(peak_vals)), 2) if peak_vals else None

        raw_dur = sum(float(x["duration_sec"]) for x in raw_list)
        pass_dur = sum(float(x["duration_sec"]) for x in pass_list)

        rows.append(
            {
                "song_group": sg,
                "included": sg not in excluded_song_groups,
                "passes_filters": len(pass_list) > 0,
                "raw_count": len(raw_list),
                "raw_duration_sec": round(raw_dur, 2),
                "raw_duration_min": round(raw_dur / 60.0, 2),
                "count": len(pass_list),
                "duration_sec": round(pass_dur, 2),
                "duration_min": round(pass_dur / 60.0, 2),
                "median_hf_hz": med_hf,
                "bw_tier": bw_bin_5_key(med_hf) if med_hf is not None else "unknown",
                "median_f0_hz": med_f0,
                "median_f0_note": hz_to_note_name(med_f0) if med_f0 else "--",
                "median_lufs": med_lufs,
                "median_peak_dbfs": med_peak,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Stratified Song-Balanced Sampling & Val Holdout
# ---------------------------------------------------------------------------


def _stratified_sample_zone(
    candidates: list[dict[str, Any]],
    budget_sec: float,
    seed: int,
) -> list[dict[str, Any]]:
    """
    Proportional stratified + round-robin balanced random sampling by song_group.

    - Groups clips by song_group, deterministically shuffles clip order within each group.
    - Computes each song_group's proportional target duration `ideal_g = budget * dur_g / total_dur`.
    - Repeatedly picks from the eligible group with the smallest normalized fill ratio
      `picked_dur[g] / ideal_g`, guaranteeing:
        1. Broadest possible song coverage (every song gets 1 clip before any song gets 2).
        2. Short songs are never skipped.
        3. Long songs never monopolize; representation scales proportionally.
        4. 100% deterministic for a given seed.
    """
    if budget_sec <= 0.0 or not candidates:
        return []
    total_dur = sum(float(c["duration_sec"]) for c in candidates)
    if budget_sec >= total_dur - 1e-6:
        # Keep all candidates in deterministic order
        return sorted(candidates, key=lambda x: (natural_sort_key(x["song_group"]), natural_sort_key(x["source_rel_path"])))

    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        grouped[c["song_group"]].append(c)

    group_keys = sorted(grouped.keys(), key=natural_sort_key)
    for g in group_keys:
        grouped[g].sort(key=lambda x: natural_sort_key(x["uid"]))
        rng.shuffle(grouped[g])

    # Randomize tie-break order across groups so round-1 order also varies cleanly with seed
    tie_order = list(group_keys)
    rng.shuffle(tie_order)
    tie_rank = {g: idx for idx, g in enumerate(tie_order)}

    ideal_dur: dict[str, float] = {}
    for g in group_keys:
        g_dur = sum(float(x["duration_sec"]) for x in grouped[g])
        ideal_dur[g] = max(1e-6, budget_sec * (g_dur / total_dur))

    picked_dur: dict[str, float] = {g: 0.0 for g in group_keys}
    selected: list[dict[str, Any]] = []
    acc = 0.0
    # Slight positive tail tolerance so we hit the target duration closely without systematic undershoot
    tail_tol = 0.75

    while acc < budget_sec - 0.25:
        rem = budget_sec - acc
        best_group: str | None = None
        best_clip_idx: int = -1
        best_key: tuple[float, int] | None = None

        for g in group_keys:
            bucket = grouped[g]
            if not bucket:
                continue
            # Prefer head of shuffled bucket; if it doesn't fit near the tail, find first fitting clip
            chosen_i = -1
            for i, clip in enumerate(bucket):
                if float(clip["duration_sec"]) <= rem + tail_tol:
                    chosen_i = i
                    break
            if chosen_i < 0:
                continue
            fill_ratio = picked_dur[g] / ideal_dur[g]
            cand_key = (fill_ratio, tie_rank[g])
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_group = g
                best_clip_idx = chosen_i

        if best_group is None:
            break
        clip = grouped[best_group].pop(best_clip_idx)
        dur = float(clip["duration_sec"])
        selected.append(clip)
        picked_dur[best_group] += dur
        acc += dur

    return selected


def _allocate_zone_budgets(
    zone_durs: dict[str, float],
    bin_spec: dict[str, Any],
    sampling_cfg: dict[str, Any],
) -> dict[str, float]:
    """Compute target duration budget (seconds) for each F0 zone."""
    mode = sampling_cfg["sampling_mode"]
    unlimited = bool(sampling_cfg["unlimited_duration"])
    zones = [k for k, _ in bin_spec["zones"]]
    total_avail = sum(zone_durs.get(z, 0.0) for z in zones)

    if total_avail <= 0.0:
        return {z: 0.0 for z in zones}

    # Mode C: Full export
    if mode == "full":
        return {z: zone_durs.get(z, 0.0) for z in zones}

    # Mode B: Strict proportional scaling
    if mode == "proportional":
        if unlimited:
            return {z: zone_durs.get(z, 0.0) for z in zones}
        target_sec = min(float(sampling_cfg["target_minutes"]) * 60.0, total_avail)
        scale = target_sec / total_avail
        return {z: zone_durs.get(z, 0.0) * scale for z in zones}

    # Mode A: Balanced custom tuning
    zp = sampling_cfg["zone_policies"]
    mid_zones = ["mid"] if bin_spec["mode"] == "adaptive" else ["mid_low", "mid_high"]

    if unlimited:
        # Keep non-high zones full (or up to their avail), and apply high_max_pct cap if active
        budgets = {z: zone_durs.get(z, 0.0) for z in zones}
        if not zp.get("high_keep_all", False):
            alpha = float(zp.get("high_max_pct", 20.0)) / 100.0
            base_other = sum(budgets[z] for z in zones if z != "high")
            if alpha <= 0.0:
                budgets["high"] = 0.0
            elif alpha < 0.999 and base_other > 0.0:
                max_high = base_other * (alpha / max(1e-6, 1.0 - alpha))
                budgets["high"] = min(zone_durs.get("high", 0.0), max_high)
        return budgets

    target_sec = min(float(sampling_cfg["target_minutes"]) * 60.0, total_avail)
    budgets = {z: 0.0 for z in zones}

    # Determine per-zone hard caps
    caps: dict[str, float] = {}
    for z in zones:
        avail_z = zone_durs.get(z, 0.0)
        if z == "low":
            if zp.get("low_keep_all", True):
                caps[z] = avail_z
            else:
                pct = zp.get("low_max_pct")
                caps[z] = min(avail_z, target_sec * (pct / 100.0)) if pct is not None else avail_z
        elif z == "high":
            if zp.get("high_keep_all", False):
                caps[z] = avail_z
            else:
                pct = float(zp.get("high_max_pct", 20.0))
                caps[z] = min(avail_z, target_sec * (pct / 100.0))
        elif z == "mid_low":
            pct = zp.get("mid_low_max_pct")
            caps[z] = min(avail_z, target_sec * (pct / 100.0)) if pct is not None else avail_z
        elif z == "mid_high":
            pct = zp.get("mid_high_max_pct")
            caps[z] = min(avail_z, target_sec * (pct / 100.0)) if pct is not None else avail_z
        elif z == "mid":
            pct = zp.get("mid_max_pct")
            caps[z] = min(avail_z, target_sec * (pct / 100.0)) if pct is not None else avail_z
        else:
            caps[z] = avail_z

    # Step 1: Allocate low
    budgets["low"] = min(caps["low"], target_sec)

    # Step 2: Allocate high up to its cap (and remaining target)
    rem_after_low = max(0.0, target_sec - budgets["low"])
    budgets["high"] = min(caps["high"], rem_after_low)

    # Step 3: Fill remaining target using mid_zones proportionally to their pool duration (water-filling)
    rem = max(0.0, target_sec - budgets["low"] - budgets["high"])
    active_mids = [z for z in mid_zones if caps[z] > 1e-6]
    while rem > 0.05 and active_mids:
        weight_sum = sum(zone_durs.get(z, 0.0) for z in active_mids)
        if weight_sum <= 1e-6:
            break
        progress = 0.0
        next_active: list[str] = []
        for z in active_mids:
            share = rem * (zone_durs.get(z, 0.0) / weight_sum)
            room = caps[z] - budgets[z]
            add = min(share, room)
            budgets[z] += add
            progress += add
            if (caps[z] - budgets[z]) > 0.05:
                next_active.append(z)
        rem = max(0.0, rem - progress)
        if progress <= 1e-6:
            break
        active_mids = next_active

    # Step 4: If mid zones ran dry and target still unmet, top up any zone still below its cap
    if rem > 0.05:
        spare_zones = [z for z in zones if (caps[z] - budgets[z]) > 0.05]
        while rem > 0.05 and spare_zones:
            weight_sum = sum(caps[z] - budgets[z] for z in spare_zones)
            if weight_sum <= 1e-6:
                break
            progress = 0.0
            next_spare: list[str] = []
            for z in spare_zones:
                room = caps[z] - budgets[z]
                add = min(room, rem * (room / weight_sum))
                budgets[z] += add
                progress += add
                if (caps[z] - budgets[z]) > 0.05:
                    next_spare.append(z)
            rem = max(0.0, rem - progress)
            if progress <= 1e-6:
                break
            spare_zones = next_spare

    # Step 5: Enforce high_max_pct against ACTUAL allocated non-high duration so high ratio never exceeds cap
    if not zp.get("high_keep_all", False):
        alpha = float(zp.get("high_max_pct", 20.0)) / 100.0
        base_other = sum(budgets[z] for z in zones if z != "high")
        if alpha <= 0.0:
            budgets["high"] = 0.0
        elif alpha < 0.999:
            max_high_actual = base_other * (alpha / max(1e-6, 1.0 - alpha))
            budgets["high"] = min(budgets["high"], max_high_actual)

    return budgets


def _select_val_holdout(
    filtered_records: list[dict[str, Any]],
    selected_train: list[dict[str, Any]],
    bin_spec: dict[str, Any],
    val_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Select N validation clips (default 3: Low / Mid / High) with ZERO overlap with train:
    1. Prefer filtered-in leftover clips (not selected for train) in the target pitch zone.
    2. Prefer clips with duration >= 2.5s and distinct song_groups.
    3. If a pitch zone has no leftovers (e.g., low_keep_all or full export), deduct from the edge
       of selected_train in that zone (preferring songs with >1 clips in train so coverage isn't lost).
    """
    if val_count <= 0 or not filtered_records:
        return selected_train, []

    rng = random.Random(seed + 7919)
    train_uids = {r["uid"] for r in selected_train}
    leftovers = [r for r in filtered_records if r["uid"] not in train_uids]

    def _coarse_zone(r: dict[str, Any]) -> str:
        zk = classify_f0_zone(r.get("median_f0_hz"), bin_spec)
        if zk == "low":
            return "low"
        if zk == "high":
            return "high"
        return "mid"

    # Build requested zone slots: e.g. 3 -> ["low", "mid", "high"]
    cycle = ["low", "mid", "high"]
    desired_slots = [cycle[i % 3] for i in range(val_count)]

    used_uids: set[str] = set()
    used_songs: set[str] = set()
    val_items: list[dict[str, Any]] = []
    train_list = list(selected_train)

    def _pick_best_from_pool(
        pool: list[dict[str, Any]],
        prefer_zone: str | None,
        train_song_counts: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        cands = [r for r in pool if r["uid"] not in used_uids]
        if prefer_zone is not None:
            cands = [r for r in cands if _coarse_zone(r) == prefer_zone]
        if not cands:
            return None

        # Assign deterministic random tie-breaker per candidate
        shuffled = list(cands)
        shuffled.sort(key=lambda x: natural_sort_key(x["uid"]))
        rng.shuffle(shuffled)
        rand_rank = {r["uid"]: i for i, r in enumerate(shuffled)}

        def _score(r: dict[str, Any]) -> tuple[int, int, int, float, int]:
            # Lower tuple = better
            dup_song = 1 if r["song_group"] in used_songs else 0
            short_pen = 0 if float(r["duration_sec"]) >= 2.5 else 1
            # When deducting from train, avoid taking the sole clip of a song
            sole_song_pen = 0
            if train_song_counts is not None:
                sole_song_pen = 1 if train_song_counts.get(r["song_group"], 0) <= 1 else 0
            # Prefer closer to ~3.0s if >= 2.5s, else longer duration
            dur_key = -float(r["duration_sec"]) if short_pen == 1 else abs(float(r["duration_sec"]) - 3.0)
            return (dup_song, short_pen, sole_song_pen, dur_key, rand_rank[r["uid"]])

        return min(cands, key=_score)

    for target_zone in desired_slots:
        # 1) Try leftover in exact target_zone
        picked = _pick_best_from_pool(leftovers, target_zone)
        origin = "leftover"

        # 2) If none in leftover for that zone, deduct from train edge in that zone (keeps low/mid/high balance!)
        if picked is None and len(train_list) > 1:
            t_counts: dict[str, int] = defaultdict(int)
            for tr in train_list:
                t_counts[tr["song_group"]] += 1
            picked = _pick_best_from_pool(train_list, target_zone, train_song_counts=t_counts)
            if picked is not None:
                origin = "train_edge"

        # 3) Fallback: any leftover regardless of zone
        if picked is None:
            picked = _pick_best_from_pool(leftovers, None)
            origin = "leftover"

        # 4) Last resort: any train clip (leave at least 1 clip in train)
        if picked is None and len(train_list) > 1:
            t_counts = defaultdict(int)
            for tr in train_list:
                t_counts[tr["song_group"]] += 1
            picked = _pick_best_from_pool(train_list, None, train_song_counts=t_counts)
            origin = "train_edge"

        if picked is None:
            break

        used_uids.add(picked["uid"])
        used_songs.add(picked["song_group"])
        val_rec = dict(picked)
        val_rec["f0_zone"] = classify_f0_zone(picked.get("median_f0_hz"), bin_spec)
        val_rec["coarse_zone"] = _coarse_zone(picked)
        val_rec["val_origin"] = origin
        val_items.append(val_rec)

        if origin == "train_edge":
            train_list = [tr for tr in train_list if tr["uid"] != picked["uid"]]

    return train_list, val_items


# ---------------------------------------------------------------------------
# Public API: Analyze / Preview / Execute Pack Export
# ---------------------------------------------------------------------------


def plan_pack(raw_config: dict[str, Any] | None, include_records: bool = False) -> dict[str, Any]:
    """
    Fast in-memory dry-run for both:
    - Live Health Dashboard (raw pool, filtered pool, song table)
    - Stratified Sampling Preview + Validation Holdout + Comparison
    """
    cfg = normalize_packer_config(raw_config)
    raw_records, source_meta, warnings = load_source_records(cfg["source"])

    flt = cfg["filters"]
    smp = cfg["sampling"]
    f0_mode = smp["f0_bin_mode"]

    pass_non_song, filtered_records = filter_records(raw_records, flt)
    song_table = build_song_table(raw_records, pass_non_song, set(flt["excluded_song_groups"]))

    # Compute bin spec on the filtered pool so adaptive M reflects the active working pool
    active_bin_spec = compute_f0_bin_spec(filtered_records if filtered_records else raw_records, f0_mode)

    raw_analytics = compute_pool_analytics(raw_records, f0_bin_mode=f0_mode, bin_spec_override=active_bin_spec)
    filtered_analytics = compute_pool_analytics(filtered_records, f0_bin_mode=f0_mode, bin_spec_override=active_bin_spec)

    # Group filtered records into F0 zones
    by_zone: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in active_bin_spec["zones"]}
    for rec in filtered_records:
        zk = classify_f0_zone(rec.get("median_f0_hz"), active_bin_spec)
        by_zone[zk].append(rec)

    zone_durs = {z: sum(float(r["duration_sec"]) for r in lst) for z, lst in by_zone.items()}
    zone_budgets = _allocate_zone_budgets(zone_durs, active_bin_spec, smp)

    # Stratified song-balanced sampling per zone
    base_seed = int(smp["seed"])
    selected_train: list[dict[str, Any]] = []
    for z_idx, (zk, _) in enumerate(active_bin_spec["zones"]):
        sampled = _stratified_sample_zone(by_zone[zk], zone_budgets.get(zk, 0.0), seed=base_seed + z_idx * 1009)
        for s in sampled:
            item_copy = dict(s)
            item_copy["f0_zone"] = zk
            selected_train.append(item_copy)

    # Deterministic final ordering (by song_group then rel_path)
    selected_train.sort(key=lambda x: (natural_sort_key(x["song_group"]), natural_sort_key(x["source_rel_path"])))

    # Validation holdout
    if smp["enable_val_holdout"] and smp["val_count"] > 0:
        selected_train, selected_val = _select_val_holdout(
            filtered_records=filtered_records,
            selected_train=selected_train,
            bin_spec=active_bin_spec,
            val_count=int(smp["val_count"]),
            seed=base_seed,
        )
    else:
        selected_val = []

    selected_analytics = compute_pool_analytics(selected_train, f0_bin_mode=f0_mode, bin_spec_override=active_bin_spec)

    val_preview = [
        {
            "song_group": v["song_group"],
            "source_rel_path": v["source_rel_path"],
            "duration_sec": round(float(v["duration_sec"]), 2),
            "hf_cutoff_hz": v["hf_cutoff_hz"],
            "median_f0_hz": v["median_f0_hz"],
            "median_f0_note": hz_to_note_name(v["median_f0_hz"]) if v.get("median_f0_hz") else "--",
            "f0_zone": v.get("f0_zone", ""),
            "coarse_zone": v.get("coarse_zone", ""),
            "val_origin": v.get("val_origin", "leftover"),
        }
        for v in selected_val
    ]

    val_summary = {
        "count": len(selected_val),
        "total_duration_sec": round(sum(float(v["duration_sec"]) for v in selected_val), 2),
        "song_count": len({v["song_group"] for v in selected_val}),
        "leftover_count": sum(1 for v in selected_val if v.get("val_origin") == "leftover"),
        "train_edge_count": sum(1 for v in selected_val if v.get("val_origin") == "train_edge"),
        "items": val_preview,
    }

    output_preview = build_pack_output_plan(
        cfg=cfg,
        source_meta=source_meta,
        selected_duration_min=float(selected_analytics["overview"]["total_duration_min"]),
        recommended_sr=selected_analytics.get("recommended_sample_rate"),
    )

    result: dict[str, Any] = {
        "config": cfg,
        "source_meta": source_meta,
        "output_preview": output_preview,
        "warnings": warnings,
        "raw_summary": raw_analytics,
        "filtered_summary": filtered_analytics,
        "selected_train_summary": selected_analytics,
        "val_summary": val_summary,
        "zone_budgets_sec": {k: round(v, 2) for k, v in zone_budgets.items()},
        "songs": song_table,
    }

    if include_records:
        result["_selected_train"] = selected_train
        result["_selected_val"] = selected_val
    return result


def run_pack_export(
    raw_config: dict[str, Any] | None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Execute non-destructive pack export into exports/<prefix>_pack_<YYYYMMDD_HHMMSS>/:
    - train_wavs/ (lossless shutil.copy2 when sourced from loudness-aligned export_summary.json,
                   or -23.0 LUFS / -1.0 dBFS alignment when sourced from raw task slices)
    - val_wavs/   (held-out validation clips, guaranteed disjoint from train_wavs)
    - pack_summary.json
    - optional sibling <pack_name>.zip
    """
    ensure_workspace_dirs()
    plan = plan_pack(raw_config, include_records=True)
    selected_train: list[dict[str, Any]] = plan.pop("_selected_train")
    selected_val: list[dict[str, Any]] = plan.pop("_selected_val")

    if not selected_train:
        raise ValueError("当前过滤与抽样条件下没有可导出的训练切片，请检查数据源或放宽过滤条件。")

    cfg = plan["config"]
    source_meta = plan["source_meta"]
    smp = cfg["sampling"]
    create_zip = bool(smp.get("create_zip", False))

    out_plan = build_pack_output_plan(
        cfg=cfg,
        source_meta=source_meta,
        selected_duration_min=float(plan["selected_train_summary"]["overview"]["total_duration_min"]),
        recommended_sr=plan["selected_train_summary"].get("recommended_sample_rate"),
    )
    output_root = Path(out_plan["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    _register_pack_root(output_root)

    base_pack_name = out_plan["pack_name"]
    staging_id = uuid.uuid4().hex[:8]
    staging_dir = output_root / f".tmp_{base_pack_name}_{staging_id}"
    tmp_zip_path = output_root / f".tmp_{base_pack_name}_{staging_id}.zip"
    train_dir = staging_dir / "train_wavs"
    val_dir = staging_dir / "val_wavs"
    train_dir.mkdir(parents=True, exist_ok=False)
    val_dir.mkdir(parents=True, exist_ok=False)

    total_files = len(selected_train) + len(selected_val)
    total_steps = total_files + (total_files if create_zip else 0)
    done_steps = 0

    if progress_cb:
        progress_cb(0, max(1, total_steps), "正在准备打包导出目录...")

    processing_logs: list[str] = list(plan.get("warnings") or [])
    train_mapping: list[dict[str, Any]] = []
    val_mapping: list[dict[str, Any]] = []

    def _write_clip(item: dict[str, Any], dst_path: Path) -> dict[str, Any]:
        src_path = Path(item["abs_path"])
        if item.get("already_aligned"):
            shutil.copyfile(src_path, dst_path)
            return {
                "copy_mode": "lossless_copy",
                "lufs_before": item.get("lufs_before"),
                "gain_applied_db": 0.0,
                "peak_limited": False,
                "fallback_used": False,
                "log": None,
            }
        proc = _export_single_wav(
            src_path=src_path,
            dst_path=dst_path,
            enable_loudness_norm=True,
            target_lufs=-23.0,
            peak_ceiling_dbfs=-1.0,
        )
        proc["copy_mode"] = "loudness_norm_23lufs"
        return proc

    try:
        for idx, item in enumerate(selected_train, start=1):
            zone = re.sub(r"[^a-zA-Z0-9_]+", "", str(item.get("f0_zone") or "train")) or "train"
            out_name = f"{idx:04d}_{zone}.wav"
            dst_path = train_dir / out_name
            proc = _write_clip(item, dst_path)
            if proc.get("log"):
                processing_logs.append(f"[train/{out_name}] {proc['log']}")
            train_mapping.append(
                {
                    "exported_path": f"train_wavs/{out_name}",
                    "source_path": item["abs_path"],
                    "source_rel_path": item["source_rel_path"],
                    "song_group": item["song_group"],
                    "duration_sec": item["duration_sec"],
                    "hf_cutoff_hz": item["hf_cutoff_hz"],
                    "median_f0_hz": item["median_f0_hz"],
                    "f0_zone": zone,
                    "role": item.get("role", "main"),
                    "lufs_before": proc.get("lufs_before"),
                    "gain_applied_db": proc.get("gain_applied_db", 0.0),
                    "peak_limited": bool(proc.get("peak_limited", False)),
                    "fallback_used": bool(proc.get("fallback_used", False)),
                    "copy_mode": proc["copy_mode"],
                }
            )
            done_steps += 1
            if progress_cb and (done_steps % 5 == 0 or done_steps == total_files):
                progress_cb(done_steps, max(1, total_steps), f"写入训练集: {out_name}")

        for idx, item in enumerate(selected_val, start=1):
            cz = re.sub(r"[^a-zA-Z0-9_]+", "", str(item.get("coarse_zone") or "val")) or "val"
            out_name = f"{idx:02d}_val_{cz}.wav"
            dst_path = val_dir / out_name
            proc = _write_clip(item, dst_path)
            if proc.get("log"):
                processing_logs.append(f"[val/{out_name}] {proc['log']}")
            val_mapping.append(
                {
                    "exported_path": f"val_wavs/{out_name}",
                    "source_path": item["abs_path"],
                    "source_rel_path": item["source_rel_path"],
                    "song_group": item["song_group"],
                    "duration_sec": item["duration_sec"],
                    "hf_cutoff_hz": item["hf_cutoff_hz"],
                    "median_f0_hz": item["median_f0_hz"],
                    "f0_zone": item.get("f0_zone", cz),
                    "coarse_zone": cz,
                    "val_origin": item.get("val_origin", "leftover"),
                    "lufs_before": proc.get("lufs_before"),
                    "gain_applied_db": proc.get("gain_applied_db", 0.0),
                    "peak_limited": bool(proc.get("peak_limited", False)),
                    "fallback_used": bool(proc.get("fallback_used", False)),
                    "copy_mode": proc["copy_mode"],
                }
            )
            done_steps += 1
            if progress_cb:
                progress_cb(done_steps, max(1, total_steps), f"写入验证集: {out_name}")

        # Atomically claim unique final pack_name & pack_dir (and reserve zip_path if create_zip)
        pack_name = base_pack_name
        suffix_idx = 2
        while True:
            cand_dir = output_root / pack_name
            cand_zip = output_root / f"{pack_name}.zip"
            if create_zip and cand_zip.exists():
                pack_name = f"{base_pack_name}_{suffix_idx}"
                suffix_idx += 1
                continue
            try:
                staging_dir.rename(cand_dir)
                pack_dir = cand_dir
                break
            except OSError:
                if cand_dir.exists():
                    pack_name = f"{base_pack_name}_{suffix_idx}"
                    suffix_idx += 1
                    continue
                raise
        staging_dir = pack_dir
        final_train_dir = pack_dir / "train_wavs"
        final_val_dir = pack_dir / "val_wavs"
        final_zip_path = (output_root / f"{pack_name}.zip") if create_zip else None

        summary: dict[str, Any] = {
            "pack_name": pack_name,
            "created_at": now_iso(),
            "pack_dir": str(pack_dir.resolve()),
            "train_wavs_dir": str(final_train_dir.resolve()),
            "val_wavs_dir": str(final_val_dir.resolve()),
            "zip_path": str(final_zip_path.resolve()) if final_zip_path else None,
            "lossless_copy": bool(source_meta.get("already_aligned")),
            "source_meta": source_meta,
            "config": cfg,
            "zone_budgets_sec": plan["zone_budgets_sec"],
            "raw_summary": {
                "overview": plan["raw_summary"]["overview"],
                "bandwidth_bins": plan["raw_summary"]["bandwidth"]["bins"],
                "f0": plan["raw_summary"]["f0"],
            },
            "filtered_summary": {
                "overview": plan["filtered_summary"]["overview"],
                "bandwidth_bins": plan["filtered_summary"]["bandwidth"]["bins"],
                "f0": plan["filtered_summary"]["f0"],
                "recommended_sample_rate": plan["filtered_summary"]["recommended_sample_rate"],
            },
            "selected_train_summary": {
                "overview": plan["selected_train_summary"]["overview"],
                "bandwidth_bins": plan["selected_train_summary"]["bandwidth"]["bins"],
                "f0": plan["selected_train_summary"]["f0"],
                "recommended_sample_rate": plan["selected_train_summary"]["recommended_sample_rate"],
                "health_checks": plan["selected_train_summary"]["health_checks"],
            },
            "val_summary": plan["val_summary"],
            "processing_logs": processing_logs,
            "train_file_mapping": train_mapping,
            "val_file_mapping": val_mapping,
        }

        summary_path = pack_dir / "pack_summary.json"
        tmp_summary = pack_dir / f".pack_summary.{staging_id}.tmp"
        with open(tmp_summary, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))

        zip_path_str: str | None = None
        if create_zip and final_zip_path is not None:
            if progress_cb:
                progress_cb(done_steps, max(1, total_steps), f"正在压缩打包 {final_zip_path.name} ...")
            with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                zf.write(tmp_summary, arcname="pack_summary.json", compress_type=zipfile.ZIP_DEFLATED)
                for idx, m in enumerate(train_mapping, start=1):
                    rel = m["exported_path"]
                    zf.write(pack_dir / rel, arcname=rel, compress_type=zipfile.ZIP_STORED)
                    done_steps += 1
                    if progress_cb and (idx % 10 == 0 or idx == len(train_mapping)):
                        progress_cb(done_steps, max(1, total_steps), f"打包 ZIP: {rel}")
                for m in val_mapping:
                    rel = m["exported_path"]
                    zf.write(pack_dir / rel, arcname=rel, compress_type=zipfile.ZIP_STORED)
                    done_steps += 1
                    if progress_cb:
                        progress_cb(done_steps, max(1, total_steps), f"打包 ZIP: {rel}")
            tmp_zip_path.replace(final_zip_path)
            zip_path_str = str(final_zip_path.resolve())

        tmp_summary.replace(summary_path)

        if progress_cb:
            progress_cb(max(1, total_steps), max(1, total_steps), "打包导出完成")

        return {
            "ok": True,
            "pack_name": pack_name,
            "pack_dir": str(pack_dir.resolve()),
            "train_wavs_dir": str(final_train_dir.resolve()),
            "val_wavs_dir": str(final_val_dir.resolve()),
            "summary_path": str(summary_path.resolve()),
            "zip_path": zip_path_str,
            "lossless_copy": summary["lossless_copy"],
            "selected_train_summary": summary["selected_train_summary"],
            "val_summary": summary["val_summary"],
            "processing_logs": processing_logs,
        }
    except Exception:
        if tmp_zip_path.exists():
            try:
                tmp_zip_path.unlink()
            except OSError:
                pass
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
