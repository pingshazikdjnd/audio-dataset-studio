"""
FastAPI backend for Audio Dataset Studio.

- Pure JSON API (no python-multipart, no file uploads)
- ThreadPoolExecutor for CPU acoustic scanning (Windows + Uvicorn safe)
- Starlette FileResponse for HTTP 206 Partial Content audio seeking with strict path checks
- 100% non-destructive on source WAV files
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_advisor import (
    CancelledByUserError,
    QuotaLimitReachedError,
    advise_review_clip,
    extract_stem_digest_wav,
    fetch_upstream_models,
    get_ai_quota_snapshot,
    inspect_separated_stem,
    test_ai_connection,
)
from audio_analyzer import (
    analyze_stem_cpu,
    analyze_wav,
    analyze_wav_reverb_only,
    apply_triage_to_manifest,
    compute_manifest_stats,
    evaluate_item_triage,
    hz_to_note_name,
    infer_song_group,
    natural_sort_key,
    refresh_song_groups_in_manifest,
    resolve_f0_profile,
)
from dataset_packer import get_registered_pack_roots, list_packer_sources, plan_pack, run_pack_export
from exporter import preview_export, run_export
from external_scorer import score_clips_external, test_external_scorer
from storage import (
    AUDIO_STEM_EXTS,
    BASE_DIR,
    DEFAULT_THRESHOLDS,
    EXPORTS_DIR,
    HUMAN_LABELS,
    MAX_UNDO_STACK,
    RESOURCE_DIR,
    create_stem_session,
    create_task,
    delete_stem_session,
    delete_task,
    ensure_workspace_dirs,
    get_task_anchors,
    get_task_lock,
    get_task_source_dir,
    is_frozen,
    list_stem_sessions,
    list_task_exports,
    list_tasks,
    load_ai_config,
    load_external_pc_map,
    load_external_scorer_config,
    load_manifest,
    load_project_state,
    load_stem_session,
    load_ui_prefs,
    lookup_pc_value,
    reset_ai_daily_usage,
    normalize_review_cursor,
    normalize_thresholds,
    now_iso,
    resolve_safe_clip_path,
    resolve_safe_stem_path,
    save_ai_config,
    save_external_scorer_config,
    save_manifest,
    save_project_state,
    save_stem_session,
    save_ui_prefs,
    stem_session_lock,
    validate_anchor_paths,
    validate_task_id,
    validate_wallpaper_path,
)

STATIC_DIR = RESOURCE_DIR / "static"

app = FastAPI(
    title="Audio Dataset Studio",
    description="音频切片机器粗筛、快捷键人工盲审与训练集按比例打包导出工具",
    version="1.0.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_hostname(host_header: str) -> str:
    raw = (host_header or "").strip()
    if not raw:
        return ""
    try:
        return (urlsplit(f"http://{raw}").hostname or "").lower()
    except Exception:
        return ""


def _is_same_host_or_loopback(candidate_host: str, req_host: str) -> bool:
    c = candidate_host.lower()
    r = req_host.lower()
    if not c or not r:
        return False
    if c == r:
        return True
    return c in _LOOPBACK_HOSTS and r in _LOOPBACK_HOSTS


@app.middleware("http")
async def _security_and_cache_middleware(request: Request, call_next):
    bind_host = (os.environ.get("AUDIO_STUDIO_HOST") or os.environ.get("RVC_STUDIO_HOST") or "127.0.0.1").strip().lower()
    req_host = _extract_hostname(request.headers.get("host", ""))
    if bind_host in _LOOPBACK_HOSTS and req_host not in _LOOPBACK_HOSTS:
        return JSONResponse({"detail": "禁止非本地 Host 访问（DNS Rebinding 防护）。"}, status_code=403)

    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            return JSONResponse({"detail": "拒绝跨站写操作请求。"}, status_code=403)

        origin = (request.headers.get("origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return JSONResponse({"detail": "拒绝空 Origin 的写操作请求。"}, status_code=403)
            orig_host = (urlsplit(origin).hostname or "").lower()
            if not _is_same_host_or_loopback(orig_host, req_host):
                return JSONResponse({"detail": "拒绝跨源写操作请求。"}, status_code=403)
        else:
            referer = (request.headers.get("referer") or "").strip()
            if referer:
                ref_host = (urlsplit(referer).hostname or "").lower()
                if not _is_same_host_or_loopback(ref_host, req_host):
                    return JSONResponse({"detail": "拒绝跨源 Referer 写操作请求。"}, status_code=403)

    response = await call_next(request)
    p = request.url.path
    if p.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


_AUTHORIZED_WALLPAPER_PATHS: set[Path] = set()
_WALLPAPER_AUTH_LOCK = threading.Lock()


def _authorize_wallpaper_path(p: Path) -> None:
    resolved = p.resolve()
    with _WALLPAPER_AUTH_LOCK:
        if len(_AUTHORIZED_WALLPAPER_PATHS) > 32:
            _AUTHORIZED_WALLPAPER_PATHS.clear()
        _AUTHORIZED_WALLPAPER_PATHS.add(resolved)


def _csv_safe_cell(val: Any) -> Any:
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val

# In-memory scan status per task_id & AI batch/stem worker states
_SCAN_STATES: dict[str, dict[str, Any]] = {}
_SCAN_LOCK = threading.Lock()
_AI_TASK_STATES: dict[str, dict[str, Any]] = {}
_AI_TASK_LOCK = threading.Lock()
_STEM_WORK_STATES: dict[str, dict[str, Any]] = {}
_STEM_WORK_LOCK = threading.Lock()
_EXPORT_STATES: dict[str, dict[str, Any]] = {}
_EXPORT_LOCK = threading.Lock()
_PACKER_STATE: dict[str, Any] = {
    "running": False,
    "total": 0,
    "done": 0,
    "percent": 0.0,
    "current_file": "",
    "error": None,
    "result": None,
    "elapsed_sec": 0.0,
}
_PACKER_LOCK = threading.Lock()
_EXT_SCORE_STATES: dict[str, dict[str, Any]] = {}
_EXT_SCORE_LOCK = threading.Lock()
_PICKER_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Request Schemas (JSON only)
# ---------------------------------------------------------------------------


class CreateTaskRequest(BaseModel):
    name: str
    source_dir: str
    task_id: str = ""
    external_csv: str = ""


class UpdateTaskRequest(BaseModel):
    name: str | None = None
    external_csv: str | None = None


class ScanRequest(BaseModel):
    mode: str = "incremental"  # "incremental" | "full"


class RecalculateRequest(BaseModel):
    thresholds: dict[str, Any] = Field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))


class LabelRequest(BaseModel):
    rel_path: str
    human_label: str | None = None
    push_undo: bool = True
    next_rel_path: str | None = None


class BatchLabelRequest(BaseModel):
    song_group: str | None = None
    rel_paths: list[str] | None = None
    human_label: str | None = None
    only_unreviewed: bool = False
    only_label: str | None = None


class AiConfigRequest(BaseModel):
    protocol: str = "gemini_decisions"
    base_url: str = "https://generativelanguage.googleapis.com"
    api_key: str | None = None
    clear_api_key: bool = False
    model: str = "gemini-decision-2"
    proxy_url: str = ""
    timeout_sec: int = 90
    reverb_reject_threshold: float | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    rpd_limit: int | None = None


class AiTestRequest(BaseModel):
    protocol: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    proxy_url: str | None = None
    timeout_sec: int | None = None
    reverb_reject_threshold: float | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    rpd_limit: int | None = None


class AdviseClipRequest(BaseModel):
    rel_path: str


class AiBatchRequest(BaseModel):
    mode: str = "sample_per_group"  # "sample_per_group" | "queue_pool"
    filter_mode: str = "auto_main_unreviewed"
    song_group: str = ""
    sample_percent: float | None = 20.0  # 1.0 ~ 100.0 (primary percentage selector)
    sample_per_group: int | None = None  # legacy fallback when sample_percent is None
    max_items: int | None = None  # optional legacy ceiling when sample_percent is None
    concurrency: int = 2
    skip_analyzed: bool = True


class ApplyAiDraftRequest(BaseModel):
    filter_mode: str = "all"
    song_group: str = ""
    only_labels: list[str] | None = None


class CreateStemSessionRequest(BaseModel):
    source_dir: str
    name: str = ""


class StemAiBatchRequest(BaseModel):
    audio_mode: str = "smart_digest"  # "smart_digest" | "full_track"
    rel_paths: list[str] | None = None
    skip_analyzed: bool = True
    concurrency: int = 2


class StemDecisionRequest(BaseModel):
    rel_paths: list[str]
    manual_decision: str | None = None  # "keep_clean" | "caution_partial" | "reject_dirty" | None


class StemExportCleanRequest(BaseModel):
    target_dir: str = ""
    include_caution: bool = False
    only_confirmed: bool = False


class AnchorsRequest(BaseModel):
    anchors: list[str] = Field(default_factory=list)


class SetAnchorFromClipRequest(BaseModel):
    slot: int = 0  # 0 or 1
    rel_path: str


class CursorRequest(BaseModel):
    filter_mode: str = "auto_main_unreviewed"
    sort_mode: str = "rel_path"
    selected_group: str = ""
    search: str = ""
    current_rel_path: str = ""


class ExportConfigRequest(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)


class PackerConfigRequest(BaseModel):
    source: dict[str, Any] = Field(default_factory=dict)
    filters: dict[str, Any] = Field(default_factory=dict)
    sampling: dict[str, Any] = Field(default_factory=dict)


class PickPathRequest(BaseModel):
    mode: str = "directory"  # "directory" | "file"
    file_kind: str = "all"  # "all" | "csv" | "wav" | "image" | "json"
    title: str = ""
    initial_dir: str = ""


class OpenFolderRequest(BaseModel):
    path: str


class ExternalScorerConfigRequest(BaseModel):
    mode: str | None = None
    name: str | None = None
    command: str | None = None
    endpoint_url: str | None = None
    timeout_sec: int | None = None
    batch_size: int | None = None
    extra_args: str | None = None


class ExternalScorerTestRequest(BaseModel):
    mode: str | None = None
    name: str | None = None
    command: str | None = None
    endpoint_url: str | None = None
    timeout_sec: int | None = None
    batch_size: int | None = None
    extra_args: str | None = None
    task_id: str | None = None


class ExternalScoreStartRequest(BaseModel):
    filter_mode: str = "all"  # "all" | "auto_main" | "auto_watch_high" | "unreviewed"
    only_unscored: bool = True
    song_group: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_scan_state(task_id: str) -> dict[str, Any]:
    with _SCAN_LOCK:
        st = _SCAN_STATES.get(task_id)
        if st is None:
            return {
                "running": False,
                "mode": None,
                "total": 0,
                "done": 0,
                "skipped_cached": 0,
                "failed": 0,
                "percent": 0.0,
                "current_file": "",
                "started_at": None,
                "finished_at": None,
                "elapsed_sec": 0.0,
                "error": None,
            }
        copy = dict(st)
        if copy["running"] and copy.get("_t0"):
            copy["elapsed_sec"] = round(time.monotonic() - copy["_t0"], 1)
        copy.pop("_t0", None)
        return copy


def _discover_wav_files(source_dir: Path) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for root, _dirs, files in os.walk(source_dir):
        root_p = Path(root)
        for fn in files:
            if fn.lower().endswith(".wav"):
                full_p = root_p / fn
                rel_p = full_p.relative_to(source_dir).as_posix()
                found.append((full_p, rel_p))
    found.sort(key=lambda x: x[1].lower())
    return found


def _run_scan_worker(task_id: str, mode: str) -> None:
    t0 = time.monotonic()
    try:
        manifest = load_manifest(task_id)
        source_dir = Path(manifest["source_dir"])
        if not source_dir.is_dir():
            raise FileNotFoundError(f"源目录不存在: {source_dir}")

        wav_list = _discover_wav_files(source_dir) if mode != "reverb_only" else []
        pc_map = load_external_pc_map(manifest.get("external_csv", "")) if mode != "reverb_only" else {}
        thresholds = normalize_thresholds(manifest.get("thresholds"))
        existing_items: dict[str, dict[str, Any]] = dict(manifest.get("items", {}))

        if mode == "reverb_only":
            targets_rev: list[tuple[Path, str]] = []
            missing_only = [
                rel_p for rel_p, it in existing_items.items()
                if it.get("reverb_risk_score") is None and not it.get("error")
            ]
            scan_keys = missing_only if missing_only else [
                rel_p for rel_p, it in existing_items.items() if not it.get("error")
            ]
            for rel_p in scan_keys:
                try:
                    fp = resolve_safe_clip_path(str(source_dir), rel_p)
                    targets_rev.append((fp, rel_p))
                except Exception:
                    continue

            total_r = len(targets_rev)
            skipped_r = max(0, len(existing_items) - total_r)
            with _SCAN_LOCK:
                _SCAN_STATES[task_id].update(
                    {
                        "total": total_r,
                        "done": 0,
                        "skipped_cached": skipped_r,
                        "failed": 0,
                        "percent": 0.0 if total_r > 0 else 100.0,
                        "current_file": "正在极速补扫单声道混响/回音指标...",
                    }
                )

            patch_buf: dict[str, dict[str, Any]] = {}
            max_workers = min(8, max(2, os.cpu_count() or 4))
            since_save = 0

            def _flush_rev_patches(final: bool = False) -> None:
                if not patch_buf and not final:
                    return
                with get_task_lock(task_id):
                    latest = load_manifest(task_id)
                    litems = latest.get("items", {})
                    for rk, rvals in patch_buf.items():
                        cur_it = litems.get(rk)
                        if cur_it is not None:
                            cur_it.update(rvals)
                    patch_buf.clear()
                    if final:
                        apply_triage_to_manifest(latest)
                    save_manifest(task_id, latest)

            if targets_rev:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    fut_map = {pool.submit(analyze_wav_reverb_only, fp): rp for fp, rp in targets_rev}
                    for fut in as_completed(fut_map):
                        rp = fut_map[fut]
                        failed_inc = 0
                        try:
                            vals = fut.result()
                            if vals:
                                patch_buf[rp] = vals
                        except Exception:
                            failed_inc = 1
                        since_save += 1
                        with _SCAN_LOCK:
                            st = _SCAN_STATES[task_id]
                            st["done"] += 1
                            st["failed"] += failed_inc
                            st["current_file"] = rp
                            st["percent"] = round((st["done"] / total_r) * 100.0, 1) if total_r > 0 else 100.0
                        if since_save >= 400:
                            _flush_rev_patches(final=False)
                            since_save = 0

            _flush_rev_patches(final=True)
            elapsed = round(time.monotonic() - t0, 1)
            with _SCAN_LOCK:
                _SCAN_STATES[task_id].update(
                    {
                        "running": False,
                        "percent": 100.0,
                        "current_file": "混响/回音补扫完成",
                        "finished_at": now_iso(),
                        "elapsed_sec": elapsed,
                        "error": None,
                    }
                )
            return

        total = len(wav_list)
        with _SCAN_LOCK:
            _SCAN_STATES[task_id].update(
                {
                    "total": total,
                    "done": 0,
                    "skipped_cached": 0,
                    "failed": 0,
                    "percent": 0.0 if total > 0 else 100.0,
                    "current_file": "正在索引 WAV 文件...",
                }
            )

        new_items: dict[str, dict[str, Any]] = {}
        to_analyze: list[tuple[Path, str, float | None, dict[str, Any] | None]] = []

        for full_p, rel_p in wav_list:
            pc_val = lookup_pc_value(pc_map, rel_p)
            prev = existing_items.get(rel_p)
            if mode == "incremental" and prev is not None and not prev.get("error"):
                try:
                    st = full_p.stat()
                    if (
                        abs(float(prev.get("mtime") or 0.0) - float(st.st_mtime)) < 1e-3
                        and int(prev.get("file_size") or -1) == int(st.st_size)
                    ):
                        kept = dict(prev)
                        kept["pc"] = pc_val
                        bucket, reasons = evaluate_item_triage(kept, thresholds)
                        kept["auto_bucket"] = bucket
                        kept["auto_reasons"] = reasons
                        new_items[rel_p] = kept
                        continue
                except OSError:
                    pass
            to_analyze.append((full_p, rel_p, pc_val, prev))

        cached_count = len(new_items)
        with _SCAN_LOCK:
            _SCAN_STATES[task_id].update(
                {
                    "done": cached_count,
                    "skipped_cached": cached_count,
                    "percent": round((cached_count / total) * 100.0, 1) if total > 0 else 100.0,
                }
            )

        max_workers = min(8, max(2, os.cpu_count() or 4))
        completed_since_save = 0

        if to_analyze:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(analyze_wav, full_p, rel_p, pc_val): (rel_p, prev)
                    for full_p, rel_p, pc_val, prev in to_analyze
                }
                for fut in as_completed(future_map):
                    rel_p, prev = future_map[fut]
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        rec = {
                            "rel_path": rel_p,
                            "filename": Path(rel_p).name,
                            "song_group": infer_song_group(rel_p),
                            "duration_sec": 0.0,
                            "sample_rate": 0,
                            "channels": 0,
                            "peak_dbfs": -120.0,
                            "max_clip_run": 0,
                            "lead_silence_sec": 0.0,
                            "trail_silence_sec": 0.0,
                            "hf_cutoff_hz": 0.0,
                            "median_f0_hz": 0.0,
                            "voiced_ratio": 0.0,
                            "active_vocal_ratio": 0.0,
                            "pc": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                    # Preserve prior human labels, AI drafts & external scores across rescans!
                    if prev is not None:
                        rec["human_label"] = prev.get("human_label")
                        rec["human_updated_at"] = prev.get("human_updated_at")
                        if prev.get("ai_analysis") is not None:
                            rec["ai_analysis"] = prev.get("ai_analysis")
                        if prev.get("ext_score") is not None:
                            rec["ext_score"] = prev.get("ext_score")
                    else:
                        rec.setdefault("human_label", None)
                        rec.setdefault("human_updated_at", None)

                    bucket, reasons = evaluate_item_triage(rec, thresholds)
                    rec["auto_bucket"] = bucket
                    rec["auto_reasons"] = reasons
                    new_items[rel_p] = rec

                    failed_inc = 1 if rec.get("error") else 0
                    completed_since_save += 1

                    with _SCAN_LOCK:
                        st = _SCAN_STATES[task_id]
                        st["done"] += 1
                        st["failed"] += failed_inc
                        st["current_file"] = rel_p
                        st["percent"] = round((st["done"] / total) * 100.0, 1) if total > 0 else 100.0

                    # Periodic checkpoint save every 120 clips so large scans are resilient
                    if completed_since_save >= 120:
                        with get_task_lock(task_id):
                            latest = load_manifest(task_id)
                            latest_items = latest.get("items", {})
                            # Merge human labels (including clears), AI results & external scores written during scan
                            for k, v in new_items.items():
                                cur = latest_items.get(k)
                                if cur:
                                    if (cur.get("human_updated_at"), cur.get("human_label")) != (
                                        v.get("human_updated_at"),
                                        v.get("human_label"),
                                    ):
                                        v["human_label"] = cur.get("human_label")
                                        v["human_updated_at"] = cur.get("human_updated_at")
                                    if cur.get("ai_analysis") is not None:
                                        v["ai_analysis"] = cur.get("ai_analysis")
                                    if cur.get("ext_score") is not None:
                                        v["ext_score"] = cur.get("ext_score")
                            latest["items"].update(new_items)
                            save_manifest(task_id, latest)
                        completed_since_save = 0

        # Final atomic save (prune files no longer in source_dir, preserve concurrent edits)
        with get_task_lock(task_id):
            latest = load_manifest(task_id)
            latest_items = latest.get("items", {})
            for k, v in new_items.items():
                cur = latest_items.get(k)
                if cur:
                    if (cur.get("human_updated_at"), cur.get("human_label")) != (
                        v.get("human_updated_at"),
                        v.get("human_label"),
                    ):
                        v["human_label"] = cur.get("human_label")
                        v["human_updated_at"] = cur.get("human_updated_at")
                    if cur.get("ai_analysis") is not None:
                        v["ai_analysis"] = cur.get("ai_analysis")
                    if cur.get("ext_score") is not None:
                        v["ext_score"] = cur.get("ext_score")
            latest["items"] = new_items
            apply_triage_to_manifest(latest)
            save_manifest(task_id, latest)

        elapsed = round(time.monotonic() - t0, 1)
        with _SCAN_LOCK:
            _SCAN_STATES[task_id].update(
                {
                    "running": False,
                    "percent": 100.0,
                    "current_file": "扫描完成",
                    "finished_at": now_iso(),
                    "elapsed_sec": elapsed,
                    "error": None,
                }
            )
    except Exception as exc:
        elapsed = round(time.monotonic() - t0, 1)
        with _SCAN_LOCK:
            _SCAN_STATES[task_id].update(
                {
                    "running": False,
                    "finished_at": now_iso(),
                    "elapsed_sec": elapsed,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )


def _enrich_item_for_ui(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    out["f0_note"] = hz_to_note_name(float(item.get("median_f0_hz") or 0.0))
    return out


# ---------------------------------------------------------------------------
# Routes: Static SPA
# ---------------------------------------------------------------------------


def _static_ver(filename: str) -> str:
    p = STATIC_DIR / filename
    try:
        return str(int(p.stat().st_mtime))
    except OSError:
        return "1"


@app.get("/")
def serve_index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="前端页面未找到: static/index.html")
    html = index_file.read_text(encoding="utf-8")
    css_v = _static_ver("styles.css")
    js_v = _static_ver("app.js")
    packer_v = _static_ver("packer.js")
    html = html.replace('href="/static/styles.css"', f'href="/static/styles.css?v={css_v}"')
    html = html.replace('src="/static/app.js"', f'src="/static/app.js?v={js_v}"')
    html = html.replace('src="/static/packer.js"', f'src="/static/packer.js?v={packer_v}"')
    return HTMLResponse(
        content=html,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/pick_path")
def api_pick_path(req: PickPathRequest) -> JSONResponse:
    """
    Open native Windows folder/file picker in an isolated stdlib tkinter subprocess.
    Running in a one-shot subprocess avoids Tcl/Tk threading issues inside Uvicorn.
    """
    mode = "file" if req.mode == "file" else "directory"
    file_kind = req.file_kind if req.file_kind in ("all", "csv", "wav", "image", "json") else "all"
    title = (req.title or ("选择文件夹" if mode == "directory" else "选择文件")).strip()
    initial_dir = (req.initial_dir or "").strip().strip('"').strip("'")

    if not _PICKER_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="文件选择窗口已打开，请先完成或关闭当前弹窗。")

    try:
        payload = json.dumps(
            {
                "mode": mode,
                "file_kind": file_kind,
                "title": title,
                "initial_dir": initial_dir,
            },
            ensure_ascii=False,
        )
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--pick-path", payload]
        else:
            picker_py = Path(__file__).resolve().parent / "path_picker.py"
            cmd = [sys.executable, str(picker_py), payload]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=300,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "无法打开系统文件选择框").strip()
            raise HTTPException(status_code=500, detail=f"系统选择框调用失败: {err_msg}")
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return JSONResponse({"cancelled": True, "path": ""})
        parsed = json.loads(lines[-1])
        chosen_path = str(parsed.get("path") or "")
        if chosen_path and mode == "file" and file_kind == "image":
            try:
                _authorize_wallpaper_path(validate_wallpaper_path(chosen_path))
            except Exception:
                pass
        return JSONResponse({"cancelled": not bool(chosen_path), "path": chosen_path})
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail="文件选择等待超时，请重试。") from exc
    finally:
        _PICKER_LOCK.release()


def _is_allowed_open_folder(target: Path) -> bool:
    """Only allow opening existing workspace exports, registered task source dirs, or registered stem dirs."""
    resolved = target.resolve()
    allowed_roots: list[Path] = [EXPORTS_DIR.resolve(), *get_registered_pack_roots()]
    for t in list_tasks():
        s = str(t.get("source_dir") or "").strip()
        if s:
            try:
                allowed_roots.append(Path(s).expanduser().resolve())
            except Exception:
                pass
    for s_item in list_stem_sessions():
        s = str(s_item.get("source_dir") or "").strip()
        if s:
            try:
                allowed_roots.append(Path(s).expanduser().resolve())
            except Exception:
                pass
    for root in allowed_roots:
        if resolved == root or resolved.is_relative_to(root):
            return True
    return False


@app.post("/api/open_folder")
def api_open_folder(req: OpenFolderRequest) -> JSONResponse:
    raw = (req.path or "").strip().strip('"').strip("'")
    if not raw:
        raise HTTPException(status_code=400, detail="目录路径不能为空。")
    p = Path(raw).expanduser().resolve()
    if not _is_allowed_open_folder(p):
        raise HTTPException(status_code=403, detail="安全限制：仅允许打开当前工作区导出目录或已登记的任务/干音目录。")
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise HTTPException(status_code=404, detail=f"目录不存在: {p}")
    try:
        if os.name == "nt":
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)], start_new_session=True)
        else:
            subprocess.Popen(["xdg-open", str(p)], start_new_session=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"无法打开文件夹: {exc}") from exc
    return JSONResponse({"ok": True, "path": str(p)})


# ---------------------------------------------------------------------------
# Routes: Task Management (Module 1)
# ---------------------------------------------------------------------------


@app.get("/api/tasks")
def api_list_tasks() -> JSONResponse:
    return JSONResponse({"tasks": list_tasks()})


@app.post("/api/tasks")
def api_create_task(req: CreateTaskRequest) -> JSONResponse:
    try:
        manifest = create_task(
            name=req.name,
            source_dir=req.source_dir,
            task_id=req.task_id,
            external_csv=req.external_csv,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    pstate = load_project_state(manifest["task_id"], manifest=manifest)
    return JSONResponse(
        {
            "task": {
                "task_id": manifest["task_id"],
                "name": manifest["name"],
                "source_dir": manifest["source_dir"],
                "external_csv": manifest["external_csv"],
                "thresholds": manifest["thresholds"],
                "anchors": pstate["anchors"],
                "review_cursor": pstate["review_cursor"],
                "undo_stack": pstate["undo_stack"],
            },
            "stats": compute_manifest_stats(manifest),
            "scan": _get_scan_state(manifest["task_id"]),
        }
    )


@app.get("/api/tasks/{task_id}")
def api_get_task(task_id: str) -> JSONResponse:
    try:
        validate_task_id(task_id)
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            groups_changed = refresh_song_groups_in_manifest(manifest)
            needs_retriage = bool(manifest.get("_needs_adaptive_retriage") and manifest.get("items"))
            if needs_retriage:
                apply_triage_to_manifest(manifest)
            if groups_changed or needs_retriage:
                save_manifest(task_id, manifest)
            pstate = load_project_state(task_id, manifest=manifest)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(
        {
            "task": {
                "task_id": manifest["task_id"],
                "name": manifest.get("name", task_id),
                "source_dir": manifest.get("source_dir", ""),
                "external_csv": manifest.get("external_csv", ""),
                "created_at": manifest.get("created_at", ""),
                "updated_at": manifest.get("updated_at", ""),
                "thresholds": manifest["thresholds"],
                "anchors": pstate["anchors"],
                "review_cursor": pstate["review_cursor"],
                "undo_stack": pstate["undo_stack"],
            },
            "stats": compute_manifest_stats(manifest),
            "scan": _get_scan_state(task_id),
            "ai_batch": _get_ai_batch_state(task_id),
            "ext_score_job": _get_ext_score_state(task_id),
        }
    )


@app.put("/api/tasks/{task_id}")
def api_update_task(task_id: str, req: UpdateTaskRequest) -> JSONResponse:
    try:
        validate_task_id(task_id)
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            if req.name is not None:
                clean_name = req.name.strip()
                if not clean_name:
                    raise ValueError("任务名称不能为空。")
                manifest["name"] = clean_name
            if req.external_csv is not None:
                csv_str = req.external_csv.strip().strip('"').strip("'")
                if csv_str:
                    p = Path(csv_str).expanduser().resolve()
                    if not p.is_file():
                        raise ValueError(f"外部 manifest.csv 不存在: {p}")
                    csv_str = str(p)
                manifest["external_csv"] = csv_str
                # Re-sync PC values immediately in memory
                pc_map = load_external_pc_map(csv_str)
                for rel_p, item in manifest.get("items", {}).items():
                    item["pc"] = lookup_pc_value(pc_map, rel_p)
                apply_triage_to_manifest(manifest)
            manifest = save_manifest(task_id, manifest)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(
        {
            "ok": True,
            "stats": compute_manifest_stats(manifest),
            "external_csv": manifest["external_csv"],
            "name": manifest["name"],
        }
    )


@app.delete("/api/tasks/{task_id}")
def api_delete_task(task_id: str) -> JSONResponse:
    try:
        validate_task_id(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if _get_scan_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="该任务正在扫描中，请等待扫描结束后再删除。")
    if _get_export_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="该任务正在导出中，请等待导出结束后再删除。")
    if _get_ai_batch_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="该任务正在运行批量 AI 诊断，请先停止再删除。")
    if _get_ext_score_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="该任务正在运行外部声学打分，请先停止再删除。")
    try:
        delete_task(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    with _SCAN_LOCK:
        _SCAN_STATES.pop(task_id, None)
    with _EXPORT_LOCK:
        _EXPORT_STATES.pop(task_id, None)
    with _AI_TASK_LOCK:
        _AI_TASK_STATES.pop(task_id, None)
    with _EXT_SCORE_LOCK:
        _EXT_SCORE_STATES.pop(task_id, None)
    return JSONResponse({"ok": True})


# ---------------------------------------------------------------------------
# Routes: Scanner & Pure-Memory Threshold Recalculation (Module 2)
# ---------------------------------------------------------------------------


@app.post("/api/tasks/{task_id}/scan")
def api_start_scan(task_id: str, req: ScanRequest) -> JSONResponse:
    mode = req.mode if req.mode in ("incremental", "full", "reverb_only") else "incremental"
    try:
        validate_task_id(task_id)
        load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if _get_ai_batch_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="当前任务正在运行批量 AI 诊断，请先等待或停止后再扫描。")
    if _get_ext_score_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="当前任务正在运行外部声学打分，请先等待或停止后再扫描。")

    with _SCAN_LOCK:
        cur = _SCAN_STATES.get(task_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="该任务已在扫描中，请勿重复启动。")
        _SCAN_STATES[task_id] = {
            "running": True,
            "mode": mode,
            "total": 0,
            "done": 0,
            "skipped_cached": 0,
            "failed": 0,
            "percent": 0.0,
            "current_file": "正在准备扫描...",
            "started_at": now_iso(),
            "finished_at": None,
            "elapsed_sec": 0.0,
            "error": None,
            "_t0": time.monotonic(),
        }

    thread = threading.Thread(
        target=_run_scan_worker,
        args=(task_id, mode),
        name=f"scan-{task_id}",
        daemon=True,
    )
    thread.start()
    return JSONResponse({"ok": True, "scan": _get_scan_state(task_id)})


@app.get("/api/tasks/{task_id}/scan/status")
def api_scan_status(task_id: str) -> JSONResponse:
    try:
        manifest = load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    st = _get_scan_state(task_id)
    payload: dict[str, Any] = {"scan": st}
    if not st["running"]:
        payload["stats"] = compute_manifest_stats(manifest)
    return JSONResponse(payload)


@app.post("/api/tasks/{task_id}/recalculate")
def api_recalculate_triage(task_id: str, req: RecalculateRequest) -> JSONResponse:
    """Instant pure-memory re-triage without reading WAV files."""
    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            manifest["thresholds"] = normalize_thresholds(req.thresholds)
            apply_triage_to_manifest(manifest)
            save_manifest(task_id, manifest)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(
        {
            "ok": True,
            "thresholds": manifest["thresholds"],
            "stats": compute_manifest_stats(manifest),
        }
    )


# ---------------------------------------------------------------------------
# Routes: Blind Review Queue, Labeling, Anchors & Audio Streaming (Module 3)
# ---------------------------------------------------------------------------


@app.get("/api/tasks/{task_id}/items")
def api_list_items(
    task_id: str,
    filter_mode: str = Query(default="auto_main_unreviewed"),
    sort_mode: str = Query(default="rel_path"),
    song_group: str = Query(default=""),
    search: str = Query(default=""),
) -> JSONResponse:
    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            raw_items = list(manifest.get("items", {}).values())
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    filtered: list[dict[str, Any]] = []
    q = search.strip().lower()

    for it in raw_items:
        ab = it.get("auto_bucket")
        hl = it.get("human_label")

        if song_group and (it.get("song_group") or "") != song_group:
            continue
        if q and q not in (it.get("rel_path") or "").lower() and q not in (it.get("song_group") or "").lower():
            continue

        if filter_mode == "auto_main_unreviewed":
            if ab != "auto_main" or hl is not None:
                continue
        elif filter_mode == "auto_watch_high_unreviewed":
            if ab != "auto_watch_high" or hl is not None:
                continue
        elif filter_mode == "all_unreviewed":
            if ab not in ("auto_main", "auto_watch_high") or hl is not None:
                continue
        elif filter_mode == "all_unreviewed_with_trash":
            if hl is not None:
                continue
        elif filter_mode == "auto_main":
            if ab != "auto_main":
                continue
        elif filter_mode == "auto_watch_high":
            if ab != "auto_watch_high":
                continue
        elif filter_mode == "auto_trash":
            if ab != "auto_trash":
                continue
        elif filter_mode in HUMAN_LABELS:
            if hl != filter_mode:
                continue
        elif filter_mode == "ai_analyzed":
            if not (isinstance(it.get("ai_analysis"), dict) and it["ai_analysis"].get("suggested_label")):
                continue
        elif filter_mode == "ai_trash":
            if (it.get("ai_analysis") or {}).get("suggested_label") != "Trash_淘汰":
                continue
        elif filter_mode == "ai_keep":
            if (it.get("ai_analysis") or {}).get("suggested_label") not in ("A_主力", "C_干净高音"):
                continue
        elif filter_mode == "unreviewed_ai_clean":
            if hl is not None or (it.get("ai_analysis") or {}).get("suggested_label") not in ("A_主力", "C_干净高音"):
                continue
        elif filter_mode == "reverb_high":
            rv = it.get("reverb_risk_score")
            if rv is None or float(rv) < 40.0:
                continue
        elif filter_mode == "ext_bad":
            ext = it.get("ext_score")
            if not isinstance(ext, dict):
                continue
            c50 = ext.get("c50_db")
            bp = ext.get("reverb_prob") if ext.get("reverb_prob") is not None else ext.get("bad_score")
            is_bad = (c50 is not None and float(c50) <= 12.0) or (bp is not None and float(bp) >= 0.55)
            if not is_bad:
                continue
        elif filter_mode == "all":
            pass

        filtered.append(_enrich_item_for_ui(it))

    if sort_mode == "song_group":
        filtered.sort(
            key=lambda x: (
                natural_sort_key(str(x.get("song_group") or "")),
                natural_sort_key(str(x.get("filename") or "")),
                natural_sort_key(str(x.get("rel_path") or "")),
            )
        )
    elif sort_mode == "reverb_desc":
        filtered.sort(
            key=lambda x: (
                -float(x.get("reverb_risk_score") if x.get("reverb_risk_score") is not None else -1.0),
                natural_sort_key(str(x.get("rel_path") or "")),
            )
        )
    else:
        filtered.sort(key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))

    return JSONResponse({"items": filtered, "total": len(filtered)})


@app.post("/api/tasks/{task_id}/label")
def api_label_item(task_id: str, req: LabelRequest) -> JSONResponse:
    if req.human_label is not None and req.human_label not in HUMAN_LABELS:
        raise HTTPException(status_code=400, detail=f"非法标签: {req.human_label}")
    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            item = manifest.get("items", {}).get(req.rel_path)
            if item is None:
                raise HTTPException(status_code=404, detail=f"未找到切片: {req.rel_path}")
            prev_label = item.get("human_label")
            ts = now_iso()
            item["human_label"] = req.human_label
            item["human_updated_at"] = ts if req.human_label is not None else None
            save_manifest(task_id, manifest)

            pstate = load_project_state(task_id, manifest=manifest)
            if req.push_undo:
                undo_stack = list(pstate.get("undo_stack") or [])
                undo_stack.append(
                    {
                        "rel_path": req.rel_path,
                        "prev_label": prev_label,
                        "new_label": req.human_label,
                        "updated_at": ts,
                    }
                )
                pstate["undo_stack"] = undo_stack[-MAX_UNDO_STACK:]
            if req.next_rel_path is not None:
                pstate["review_cursor"]["current_rel_path"] = req.next_rel_path
            pstate = save_project_state(task_id, pstate)

            stats = compute_manifest_stats(manifest)
            enriched = _enrich_item_for_ui(item)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return JSONResponse(
        {
            "ok": True,
            "item": enriched,
            "stats": stats,
            "undo_stack": pstate["undo_stack"],
        }
    )


@app.post("/api/tasks/{task_id}/undo")
def api_undo_label(task_id: str) -> JSONResponse:
    """Pop the latest labeling action from persisted project.json undo_stack and restore manifest.json."""
    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            pstate = load_project_state(task_id, manifest=manifest)
            undo_stack = list(pstate.get("undo_stack") or [])
            if not undo_stack:
                raise HTTPException(status_code=400, detail="没有可撤回的操作。")

            op = undo_stack.pop()
            rel_path = op["rel_path"]
            prev_label = op.get("prev_label")
            item = manifest.get("items", {}).get(rel_path)
            if item is not None:
                item["human_label"] = prev_label
                item["human_updated_at"] = now_iso() if prev_label is not None else None
                save_manifest(task_id, manifest)

            pstate["undo_stack"] = undo_stack
            pstate["review_cursor"]["current_rel_path"] = rel_path
            pstate = save_project_state(task_id, pstate)

            stats = compute_manifest_stats(manifest)
            enriched = _enrich_item_for_ui(item) if item is not None else None
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return JSONResponse(
        {
            "ok": True,
            "undone": op,
            "item": enriched,
            "stats": stats,
            "undo_stack": pstate["undo_stack"],
        }
    )


@app.post("/api/tasks/{task_id}/batch_label")
def api_batch_label(task_id: str, req: BatchLabelRequest) -> JSONResponse:
    if req.human_label is not None and req.human_label not in HUMAN_LABELS:
        raise HTTPException(status_code=400, detail=f"非法标签: {req.human_label}")
    if req.only_label is not None and req.only_label not in HUMAN_LABELS:
        raise HTTPException(status_code=400, detail=f"非法筛选标签: {req.only_label}")
    if not req.song_group and not req.rel_paths:
        raise HTTPException(status_code=400, detail="请指定 song_group 或 rel_paths。")

    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            items = manifest.get("items", {})
            updated = 0
            ts = now_iso() if req.human_label is not None else None

            if req.rel_paths:
                targets = [items[p] for p in req.rel_paths if p in items]
            else:
                targets = [
                    it for it in items.values() if (it.get("song_group") or "") == req.song_group
                ]

            for it in targets:
                if req.only_unreviewed and it.get("human_label") is not None:
                    continue
                if req.only_label is not None and it.get("human_label") != req.only_label:
                    continue
                it["human_label"] = req.human_label
                it["human_updated_at"] = ts
                updated += 1

            save_manifest(task_id, manifest)
            stats = compute_manifest_stats(manifest)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return JSONResponse({"ok": True, "updated_count": updated, "stats": stats})


@app.put("/api/tasks/{task_id}/anchors")
def api_save_anchors(task_id: str, req: AnchorsRequest) -> JSONResponse:
    try:
        cleaned = validate_anchor_paths(req.anchors)
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            manifest["anchors"] = cleaned
            save_manifest(task_id, manifest)
            pstate = load_project_state(task_id, manifest=manifest)
            pstate["anchors"] = cleaned
            save_project_state(task_id, pstate)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "anchors": cleaned})


@app.post("/api/tasks/{task_id}/anchors/from_clip")
def api_set_anchor_from_clip(task_id: str, req: SetAnchorFromClipRequest) -> JSONResponse:
    slot = 0 if req.slot <= 0 else 1
    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            pstate = load_project_state(task_id, manifest=manifest)
            clip_path = resolve_safe_clip_path(manifest["source_dir"], req.rel_path)
            anchors = list(pstate.get("anchors") or manifest.get("anchors") or [])
            while len(anchors) <= slot:
                anchors.append("")
            anchors[slot] = str(clip_path)
            cleaned = validate_anchor_paths(anchors)
            manifest["anchors"] = cleaned
            save_manifest(task_id, manifest)
            pstate["anchors"] = cleaned
            save_project_state(task_id, pstate)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "anchors": cleaned})


@app.post("/api/tasks/{task_id}/cursor")
def api_save_cursor(task_id: str, req: CursorRequest) -> JSONResponse:
    try:
        with get_task_lock(task_id):
            pstate = load_project_state(task_id)
            pstate["review_cursor"] = normalize_review_cursor(
                {
                    "filter_mode": req.filter_mode,
                    "sort_mode": req.sort_mode,
                    "selected_group": req.selected_group,
                    "search": req.search,
                    "current_rel_path": req.current_rel_path,
                }
            )
            save_project_state(task_id, pstate)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"ok": True})


@app.get("/api/tasks/{task_id}/audio")
def api_stream_clip_audio(task_id: str, rel_path: str = Query(...)) -> FileResponse:
    """Stream task WAV clip with Starlette FileResponse (automatic HTTP 206 Range support, lock-free)."""
    try:
        source_dir = get_task_source_dir(task_id)
        safe_path = resolve_safe_clip_path(source_dir, rel_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return FileResponse(
        str(safe_path),
        media_type="audio/wav",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/tasks/{task_id}/anchor_audio")
def api_stream_anchor_audio(task_id: str, index: int = Query(default=0, ge=0, le=1)) -> FileResponse:
    """Stream validated golden anchor WAV with HTTP 206 Range support (lock-free)."""
    try:
        anchors = get_task_anchors(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if index >= len(anchors):
        raise HTTPException(status_code=404, detail=f"未配置黄金锚点 #{index + 1}。")
    anchor_path = Path(anchors[index]).resolve()
    if not anchor_path.is_file() or anchor_path.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail=f"锚点文件不存在: {anchor_path}")

    return FileResponse(
        str(anchor_path),
        media_type="audio/wav",
        headers={"Cache-Control": "private, max-age=300"},
    )


# ---------------------------------------------------------------------------
# Routes: Proportional Assembly Preview & Export (Module 4)
# ---------------------------------------------------------------------------


@app.post("/api/tasks/{task_id}/export/preview")
def api_preview_export(task_id: str, req: ExportConfigRequest) -> JSONResponse:
    try:
        manifest = load_manifest(task_id)
        result = preview_export(manifest, req.config)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


def _get_export_state(task_id: str) -> dict[str, Any]:
    with _EXPORT_LOCK:
        st = _EXPORT_STATES.get(task_id)
        if st is None:
            return {
                "running": False,
                "total": 0,
                "done": 0,
                "percent": 0.0,
                "current_file": "",
                "error": None,
                "summary": None,
                "elapsed_sec": 0.0,
            }
        cp = dict(st)
        if cp.get("running") and cp.get("_t0"):
            cp["elapsed_sec"] = round(time.monotonic() - cp["_t0"], 1)
        cp.pop("_t0", None)
        return cp


def _run_export_worker(task_id: str, config: dict[str, Any]) -> None:
    t0 = time.monotonic()

    def _on_progress(done: int, total: int, cur_file: str) -> None:
        with _EXPORT_LOCK:
            st = _EXPORT_STATES.get(task_id)
            if st is not None:
                st["done"] = done
                st["total"] = total
                st["current_file"] = cur_file
                st["percent"] = round((done / total) * 100.0, 1) if total > 0 else 100.0

    try:
        manifest = load_manifest(task_id)
        summary = run_export(manifest, config, progress_cb=_on_progress)
        with _EXPORT_LOCK:
            st = _EXPORT_STATES[task_id]
            st["running"] = False
            st["percent"] = 100.0
            st["current_file"] = "导出完成"
            st["summary"] = summary
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except Exception as exc:
        with _EXPORT_LOCK:
            st = _EXPORT_STATES[task_id]
            st["running"] = False
            st["error"] = str(exc)
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)


@app.post("/api/tasks/{task_id}/export/run")
def api_run_export(task_id: str, req: ExportConfigRequest) -> JSONResponse:
    try:
        validate_task_id(task_id)
        load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    with _EXPORT_LOCK:
        cur = _EXPORT_STATES.get(task_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="当前任务正在导出中，请稍候。")
        _EXPORT_STATES[task_id] = {
            "running": True,
            "total": 0,
            "done": 0,
            "percent": 0.0,
            "current_file": "正在执行同步导出...",
            "error": None,
            "summary": None,
            "elapsed_sec": 0.0,
            "_t0": time.monotonic(),
        }
    t0 = time.monotonic()
    try:
        manifest = load_manifest(task_id)
        summary = run_export(manifest, req.config)
        with _EXPORT_LOCK:
            st = _EXPORT_STATES[task_id]
            st["running"] = False
            st["percent"] = 100.0
            st["current_file"] = "导出完成"
            st["summary"] = summary
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except FileNotFoundError as exc:
        with _EXPORT_LOCK:
            _EXPORT_STATES[task_id]["running"] = False
            _EXPORT_STATES[task_id]["error"] = str(exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        with _EXPORT_LOCK:
            _EXPORT_STATES[task_id]["running"] = False
            _EXPORT_STATES[task_id]["error"] = str(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        with _EXPORT_LOCK:
            _EXPORT_STATES[task_id]["running"] = False
            _EXPORT_STATES[task_id]["error"] = str(exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "summary": summary})


@app.post("/api/tasks/{task_id}/export/start")
def api_start_export(task_id: str, req: ExportConfigRequest) -> JSONResponse:
    try:
        load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    with _EXPORT_LOCK:
        cur = _EXPORT_STATES.get(task_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="当前任务正在导出中，请稍候。")
        _EXPORT_STATES[task_id] = {
            "running": True,
            "total": 0,
            "done": 0,
            "percent": 0.0,
            "current_file": "正在准备导出方案...",
            "error": None,
            "summary": None,
            "elapsed_sec": 0.0,
            "_t0": time.monotonic(),
        }
    th = threading.Thread(
        target=_run_export_worker,
        args=(task_id, dict(req.config)),
        name=f"export-{task_id}",
        daemon=True,
    )
    th.start()
    return JSONResponse({"ok": True, "export": _get_export_state(task_id)})


@app.get("/api/tasks/{task_id}/export/status")
def api_export_status(task_id: str) -> JSONResponse:
    return JSONResponse({"export": _get_export_state(task_id)})


@app.get("/api/tasks/{task_id}/exports")
def api_list_exports(task_id: str) -> JSONResponse:
    try:
        load_manifest(task_id)
        exports = list_task_exports(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"exports": exports})


# ---------------------------------------------------------------------------
# Routes: Gemini Decision Config & Slice Copilot (Module 5A)
# ---------------------------------------------------------------------------


def _merge_transient_ai_cfg(req: AiTestRequest | None) -> dict[str, Any]:
    saved = load_ai_config(include_secret=True)
    if req is None:
        return saved
    out = dict(saved)
    if req.protocol is not None and req.protocol.strip() in ("gemini_decisions", "gemini_native", "openai_compat"):
        out["protocol"] = req.protocol.strip()
    if req.base_url is not None and req.base_url.strip():
        cand_url = req.base_url.strip().rstrip("/")
        if not (cand_url.startswith("http://") or cand_url.startswith("https://")):
            raise ValueError("API 地址必须以 http:// 或 https:// 开头。")
        out["base_url"] = cand_url
    if req.api_key is not None and req.api_key.strip():
        s = req.api_key.strip()
        if "..." not in s or s != saved.get("api_key_masked"):
            out["api_key"] = s
    if req.model is not None and req.model.strip():
        out["model"] = req.model.strip()
    if req.proxy_url is not None:
        out["proxy_url"] = req.proxy_url.strip()
    if req.timeout_sec is not None:
        out["timeout_sec"] = max(15, min(300, int(req.timeout_sec)))
    if req.reverb_reject_threshold is not None:
        out["reverb_reject_threshold"] = round(max(0.50, min(0.98, float(req.reverb_reject_threshold))), 2)
    if req.rpm_limit is not None:
        out["rpm_limit"] = max(0, min(100000, int(req.rpm_limit)))
    if req.tpm_limit is not None:
        out["tpm_limit"] = max(0, min(50000000, int(req.tpm_limit)))
    if req.rpd_limit is not None:
        out["rpd_limit"] = max(0, min(10000000, int(req.rpd_limit)))
    return out


@app.get("/api/env")
def api_get_env_info() -> JSONResponse:
    pkgs = [
        ("numpy", "音频数组与矢量运算"),
        ("scipy", "Welch 功率谱与带宽分析"),
        ("soundfile", "WAV / FLAC / MP3 读写"),
        ("praat-parselmouth", "纯 CPU 基频 F0 与发声比例"),
        ("pyloudnorm", "导出响度对齐 (-23 LUFS)"),
        ("fastapi", "本地 Web API 服务"),
        ("uvicorn", "ASGI 服务容器"),
    ]
    pkg_rows = []
    for pkg_name, role in pkgs:
        try:
            ver = importlib.metadata.version(pkg_name)
        except Exception:
            ver = "未知"
        pkg_rows.append({"name": pkg_name, "version": ver, "role": role})

    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    lock_files = [
        name
        for name in ("pyproject.toml", "uv.lock", "requirements.txt")
        if (RESOURCE_DIR / name).is_file() or (BASE_DIR / name).is_file()
    ]
    lock_desc = " + ".join(lock_files) if lock_files else "无锁文件"
    if is_frozen():
        py_strategy = f"桌面独立打包版（内置 Python {platform.python_version()} 运行时与全部核心声学依赖）"
    elif in_venv:
        py_strategy = f"uv 锁定 ({lock_desc}) · 当前运行于隔离 .venv"
    else:
        py_strategy = f"uv 锁定 ({lock_desc}) · 当前优先复用本机全局 Python {platform.python_version()}"
    return JSONResponse(
        {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "in_venv": in_venv,
            "lock_files": lock_files,
            "python_pkg_strategy": py_strategy,
            "frontend_pkg_strategy": "纯静态 HTML / CSS / Vanilla JS（零 Node.js / 零 npm / 零 pnpm 构建）",
            "proxy_support": "内置 Python 3.11 标准库 SOCKS5 / SOCKS5h 与 HTTP CONNECT 代理",
            "packages": pkg_rows,
        }
    )


class UiPrefsRequest(BaseModel):
    theme: str | None = None
    bg_image_path: str | None = None
    bg_overlay: int | None = None
    card_opacity: int | None = None
    glass_blur: int | None = None
    bg_fit: str | None = None


@app.get("/api/ui/prefs")
def api_get_ui_prefs() -> JSONResponse:
    return JSONResponse({"prefs": load_ui_prefs()})


@app.put("/api/ui/prefs")
def api_save_ui_prefs(req: UiPrefsRequest) -> JSONResponse:
    try:
        prefs = save_ui_prefs(req.model_dump(exclude_none=True))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if prefs.get("bg_image_path"):
        try:
            _authorize_wallpaper_path(Path(prefs["bg_image_path"]))
        except Exception:
            pass
    return JSONResponse({"ok": True, "prefs": prefs})


@app.get("/api/ui/wallpaper")
def api_get_wallpaper(path: str = Query(default="")) -> FileResponse:
    saved_bg = str(load_ui_prefs().get("bg_image_path") or "").strip()
    req_path = (path or "").strip()
    target = req_path or saved_bg
    try:
        resolved = validate_wallpaper_path(target)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved_resolved: Path | None = None
    if saved_bg:
        try:
            saved_resolved = Path(saved_bg).expanduser().resolve()
        except Exception:
            saved_resolved = None
    with _WALLPAPER_AUTH_LOCK:
        is_authorized = (saved_resolved is not None and resolved == saved_resolved) or (
            resolved in _AUTHORIZED_WALLPAPER_PATHS
        )
    if not is_authorized:
        raise HTTPException(status_code=403, detail="安全限制：仅允许访问已保存或经系统选择框挑选的壁纸图片。")
    return FileResponse(path=str(resolved), headers={"Cache-Control": "no-cache"})


@app.get("/api/ai/config")
def api_get_ai_config() -> JSONResponse:
    cfg = load_ai_config(include_secret=False)
    return JSONResponse({"config": cfg, "quota": get_ai_quota_snapshot(cfg)})


@app.post("/api/ai/quota/reset_daily")
def api_reset_ai_daily_quota() -> JSONResponse:
    cfg = load_ai_config(include_secret=False)
    reset_ai_daily_usage(cfg.get("model"))
    return JSONResponse({"ok": True, "quota": get_ai_quota_snapshot(cfg)})


@app.put("/api/ai/config")
def api_save_ai_config(req: AiConfigRequest) -> JSONResponse:
    try:
        saved = save_ai_config(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "config": saved, "quota": get_ai_quota_snapshot(saved)})


@app.post("/api/ai/models")
def api_list_ai_models(req: AiTestRequest | None = None) -> JSONResponse:
    try:
        cfg = _merge_transient_ai_cfg(req)
        res = fetch_upstream_models(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    models = res.get("models") or []
    return JSONResponse({"ok": True, "endpoint": res.get("endpoint", ""), "count": len(models), "models": models})


@app.post("/api/ai/test")
def api_test_ai(req: AiTestRequest | None = None) -> JSONResponse:
    try:
        cfg = _merge_transient_ai_cfg(req)
        result = test_ai_connection(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/api/tasks/{task_id}/ai/advise_clip")
def api_ai_advise_clip(task_id: str, req: AdviseClipRequest) -> JSONResponse:
    cfg = load_ai_config(include_secret=True)
    if not cfg.get("api_key"):
        raise HTTPException(status_code=400, detail="尚未配置 Gemini API Key，请先打开右上角「⚙ 设置」。")
    try:
        manifest = load_manifest(task_id)
        items = manifest.get("items", {})
        item = items.get(req.rel_path)
        if item is None:
            raise HTTPException(status_code=404, detail=f"未找到切片: {req.rel_path}")
        clip_path = resolve_safe_clip_path(manifest["source_dir"], req.rel_path)
        f0_prof = resolve_f0_profile(list(items.values()), manifest.get("thresholds"))
        eff_high_hz = float(f0_prof.get("effective_high_f0_hz") or 370.0)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        ai_res = advise_review_clip(clip_path, item, cfg, eff_high_f0_hz=eff_high_hz)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini 诊断失败: {exc}") from exc

    with get_task_lock(task_id):
        latest = load_manifest(task_id)
        target = latest.get("items", {}).get(req.rel_path)
        if target is None:
            raise HTTPException(status_code=404, detail=f"未找到切片: {req.rel_path}")
        target["ai_analysis"] = ai_res
        save_manifest(task_id, latest)
        stats = compute_manifest_stats(latest)
        enriched = _enrich_item_for_ui(target)

    return JSONResponse({"ok": True, "item": enriched, "stats": stats})


def _get_ai_batch_state(task_id: str) -> dict[str, Any]:
    with _AI_TASK_LOCK:
        st = _AI_TASK_STATES.get(task_id)
        if st is None:
            cp = {
                "running": False,
                "cancel_requested": False,
                "total": 0,
                "done": 0,
                "failed": 0,
                "percent": 0.0,
                "current_file": "",
                "last_error": None,
                "elapsed_sec": 0.0,
            }
        else:
            cp = dict(st)
            if cp.get("running") and cp.get("_t0"):
                cp["elapsed_sec"] = round(time.monotonic() - cp["_t0"], 1)
            cp.pop("_t0", None)
    cp["quota"] = get_ai_quota_snapshot(load_ai_config(include_secret=False))
    return cp


def _run_ai_batch_worker(task_id: str, target_rels: list[str], eff_high_hz: float, concurrency: int) -> None:
    t0 = time.monotonic()
    try:
        cfg = load_ai_config(include_secret=True)
        manifest = load_manifest(task_id)
        source_dir = manifest["source_dir"]
        items_snapshot = manifest.get("items", {})
        results_buf: dict[str, dict[str, Any]] = {}

        def _is_cancelled() -> bool:
            with _AI_TASK_LOCK:
                return bool(_AI_TASK_STATES.get(task_id, {}).get("cancel_requested"))

        def _process_one(rp: str) -> tuple[str, dict[str, Any] | None, str | None, bool]:
            if _is_cancelled():
                return rp, None, None, False
            it_meta = items_snapshot.get(rp)
            if not it_meta:
                return rp, None, "切片不存在", False
            clip_p = resolve_safe_clip_path(source_dir, rp)
            try:
                res = advise_review_clip(
                    clip_p,
                    it_meta,
                    cfg,
                    eff_high_f0_hz=eff_high_hz,
                    cancel_check=_is_cancelled,
                )
                return rp, res, None, False
            except CancelledByUserError:
                return rp, None, None, False
            except QuotaLimitReachedError as exc:
                with _AI_TASK_LOCK:
                    if task_id in _AI_TASK_STATES:
                        _AI_TASK_STATES[task_id]["cancel_requested"] = True
                return rp, None, str(exc), True

        total = len(target_rels)
        completed_since_save = 0
        with ThreadPoolExecutor(max_workers=max(1, min(6, concurrency))) as pool:
            futs = [pool.submit(_process_one, rp) for rp in target_rels]
            for fut in as_completed(futs):
                cancelled = _is_cancelled()
                rp = ""
                err_msg: str | None = None
                ai_res: dict[str, Any] | None = None
                quota_hit = False
                try:
                    rp, ai_res, err_msg, quota_hit = fut.result()
                except Exception as exc:
                    err_msg = str(exc)

                if ai_res is not None and rp:
                    results_buf[rp] = ai_res
                    completed_since_save += 1

                with _AI_TASK_LOCK:
                    st = _AI_TASK_STATES[task_id]
                    if not (cancelled and ai_res is None and err_msg is None):
                        if not quota_hit:
                            st["done"] += 1
                    if err_msg:
                        if not quota_hit:
                            st["failed"] += 1
                        st["last_error"] = err_msg
                    if rp:
                        st["current_file"] = rp
                    st["percent"] = round((st["done"] / total) * 100.0, 1) if total > 0 else 100.0

                if completed_since_save >= 8 and results_buf:
                    flush = dict(results_buf)
                    results_buf.clear()
                    completed_since_save = 0
                    with get_task_lock(task_id):
                        latest = load_manifest(task_id)
                        for k, v in flush.items():
                            if k in latest.get("items", {}):
                                latest["items"][k]["ai_analysis"] = v
                        save_manifest(task_id, latest)

        if results_buf:
            with get_task_lock(task_id):
                latest = load_manifest(task_id)
                for k, v in results_buf.items():
                    if k in latest.get("items", {}):
                        latest["items"][k]["ai_analysis"] = v
                save_manifest(task_id, latest)

        with _AI_TASK_LOCK:
            st = _AI_TASK_STATES[task_id]
            st["running"] = False
            st["percent"] = 100.0 if not st.get("cancel_requested") else st["percent"]
            st["current_file"] = "已停止" if st.get("cancel_requested") else "批量 AI 诊断完成"
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except Exception as exc:
        with _AI_TASK_LOCK:
            st = _AI_TASK_STATES[task_id]
            st["running"] = False
            st["last_error"] = str(exc)
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)


def _pick_evenly_spaced(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    n = len(items)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return list(items)
    if count == 1:
        # Middle clip is typically more representative than intro/outro
        return [items[n // 2]]
    idxs = sorted({int(round(i * (n - 1) / float(count - 1))) for i in range(count)})
    return [items[idx] for idx in idxs]


def _select_ai_batch_targets(raw_items: list[dict[str, Any]], req: AiBatchRequest) -> dict[str, Any]:
    def _matches_filter(it: dict[str, Any]) -> bool:
        ab = it.get("auto_bucket")
        hl = it.get("human_label")
        if req.song_group and (it.get("song_group") or "") != req.song_group:
            return False
        if req.skip_analyzed and isinstance(it.get("ai_analysis"), dict) and it["ai_analysis"].get("suggested_label"):
            return False
        fm = req.filter_mode
        if fm == "auto_main_unreviewed":
            return ab == "auto_main" and hl is None
        if fm == "auto_watch_high_unreviewed":
            return ab == "auto_watch_high" and hl is None
        if fm == "all_unreviewed":
            return ab in ("auto_main", "auto_watch_high") and hl is None
        if fm == "auto_main":
            return ab == "auto_main"
        if fm == "auto_watch_high":
            return ab == "auto_watch_high"
        if fm == "all":
            return True
        return hl is None

    pool_cands = [it for it in raw_items if _matches_filter(it) and not it.get("error")]
    pool_cands.sort(key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))

    matched_total = len(pool_cands)
    matched_groups = len({str(it.get("song_group") or "default") for it in pool_cands})
    targets: list[dict[str, Any]] = []

    if req.sample_percent is not None:
        pct = max(1.0, min(100.0, float(req.sample_percent)))
        if matched_total > 0:
            if req.mode == "sample_per_group" and not req.song_group:
                by_group: dict[str, list[dict[str, Any]]] = {}
                for it in pool_cands:
                    sg = str(it.get("song_group") or "default")
                    by_group.setdefault(sg, []).append(it)
                for sg in sorted(by_group.keys(), key=natural_sort_key):
                    grp = by_group[sg]
                    if pct >= 100.0:
                        targets.extend(grp)
                    else:
                        k = max(1, min(len(grp), int(round(len(grp) * pct / 100.0))))
                        targets.extend(_pick_evenly_spaced(grp, k))
            else:
                if pct >= 100.0:
                    targets = list(pool_cands)
                else:
                    k = max(1, min(matched_total, int(round(matched_total * pct / 100.0))))
                    targets = _pick_evenly_spaced(pool_cands, k)
    else:
        # Legacy explicit-count fallback
        max_items = max(1, min(10000, int(req.max_items or 150)))
        sample_n = max(1, min(50, int(req.sample_per_group or 3)))
        if req.mode == "sample_per_group" and not req.song_group:
            by_group = {}
            for it in pool_cands:
                sg = str(it.get("song_group") or "default")
                by_group.setdefault(sg, []).append(it)
            for sg in sorted(by_group.keys(), key=natural_sort_key):
                grp = by_group[sg]
                targets.extend(_pick_evenly_spaced(grp, sample_n))
                if len(targets) >= max_items:
                    break
            targets = targets[:max_items]
        else:
            targets = pool_cands[:max_items]

    selected_count = len(targets)
    selected_groups = len({str(it.get("song_group") or "default") for it in targets})
    eff_pct = round((selected_count / matched_total) * 100.0, 1) if matched_total > 0 else 0.0
    return {
        "targets": targets,
        "matched_total": matched_total,
        "matched_groups": matched_groups,
        "selected_count": selected_count,
        "selected_groups": selected_groups,
        "effective_percent": eff_pct,
    }


@app.post("/api/tasks/{task_id}/ai/batch/preview")
def api_ai_batch_preview(task_id: str, req: AiBatchRequest) -> JSONResponse:
    try:
        manifest = load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    raw_items = list(manifest.get("items", {}).values())
    sel = _select_ai_batch_targets(raw_items, req)
    targets = sel["targets"]
    cfg = load_ai_config(include_secret=False)
    quota = get_ai_quota_snapshot(cfg)

    est_text_per_clip = 1050 if cfg.get("protocol") == "gemini_decisions" else 650
    est_total_tokens = int(
        round(
            sum(
                est_text_per_clip + max(1.0, float(it.get("duration_sec") or 4.0)) * 32.0
                for it in targets
            )
        )
    )
    eff_rpm = max(1.0, quota["rpm_limit"] * 0.92) if quota["rpm_limit"] > 0 else 0.0
    eff_tpm = max(1000.0, quota["tpm_limit"] * 0.92) if quota["tpm_limit"] > 0 else 0.0
    min_by_rpm = (sel["selected_count"] / eff_rpm) if eff_rpm > 0 else 0.0
    min_by_tpm = (est_total_tokens / eff_tpm) if eff_tpm > 0 else 0.0
    conc = max(1, min(6, int(req.concurrency or 2)))
    min_by_net = (sel["selected_count"] * 1.5 / conc) / 60.0
    est_minutes = round(max(min_by_rpm, min_by_tpm, min_by_net), 1) if sel["selected_count"] > 0 else 0.0
    rpd_rem = quota.get("rpd_remaining")
    will_exceed_rpd = bool(rpd_rem is not None and sel["selected_count"] > rpd_rem)

    return JSONResponse(
        {
            "matched_total": sel["matched_total"],
            "matched_groups": sel["matched_groups"],
            "selected_count": sel["selected_count"],
            "selected_groups": sel["selected_groups"],
            "effective_percent": sel["effective_percent"],
            "est_total_tokens": est_total_tokens,
            "est_minutes": est_minutes,
            "quota": quota,
            "will_exceed_rpd": will_exceed_rpd,
        }
    )


@app.post("/api/tasks/{task_id}/ai/batch/start")
def api_ai_batch_start(task_id: str, req: AiBatchRequest) -> JSONResponse:
    cfg = load_ai_config(include_secret=True)
    if not cfg.get("api_key"):
        raise HTTPException(status_code=400, detail="尚未配置 Gemini API Key，请先点击右上角「⚙ 设置」。")
    try:
        manifest = load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    raw_items = list(manifest.get("items", {}).values())
    f0_prof = resolve_f0_profile(raw_items, manifest.get("thresholds"))
    eff_high_hz = float(f0_prof.get("effective_high_f0_hz") or 370.0)

    sel = _select_ai_batch_targets(raw_items, req)
    targets = sel["targets"]

    if not targets:
        raise HTTPException(status_code=400, detail="当前筛选下没有符合条件且未分析的切片。")

    target_rels = [str(it["rel_path"]) for it in targets]
    with _AI_TASK_LOCK:
        cur = _AI_TASK_STATES.get(task_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="当前任务已有 Gemini 批量诊断正在运行。")
        _AI_TASK_STATES[task_id] = {
            "running": True,
            "cancel_requested": False,
            "total": len(target_rels),
            "done": 0,
            "failed": 0,
            "percent": 0.0,
            "current_file": "准备启动 Gemini...",
            "last_error": None,
            "elapsed_sec": 0.0,
            "_t0": time.monotonic(),
        }

    th = threading.Thread(
        target=_run_ai_batch_worker,
        args=(task_id, target_rels, eff_high_hz, req.concurrency),
        name=f"ai-batch-{task_id}",
        daemon=True,
    )
    th.start()
    return JSONResponse({"ok": True, "ai_batch": _get_ai_batch_state(task_id)})


@app.post("/api/tasks/{task_id}/ai/batch/stop")
def api_ai_batch_stop(task_id: str) -> JSONResponse:
    with _AI_TASK_LOCK:
        if task_id in _AI_TASK_STATES:
            _AI_TASK_STATES[task_id]["cancel_requested"] = True
    return JSONResponse({"ok": True, "ai_batch": _get_ai_batch_state(task_id)})


@app.get("/api/tasks/{task_id}/ai/batch/status")
def api_ai_batch_status(task_id: str) -> JSONResponse:
    try:
        manifest = load_manifest(task_id)
        stats = compute_manifest_stats(manifest)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"ai_batch": _get_ai_batch_state(task_id), "stats": stats})


@app.post("/api/tasks/{task_id}/ai/apply_drafts")
def api_ai_apply_drafts(task_id: str, req: ApplyAiDraftRequest) -> JSONResponse:
    """Apply AI suggestions ONLY to currently unreviewed items (never overwrites human labels)."""
    allowed_set = set(req.only_labels) if req.only_labels else set(("A_主力", "B_备选", "C_干净高音", "Trash_淘汰"))
    try:
        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            ts = now_iso()
            updated = 0
            for it in manifest.get("items", {}).values():
                if it.get("human_label") is not None:
                    continue
                if req.song_group and (it.get("song_group") or "") != req.song_group:
                    continue
                if req.filter_mode == "auto_main" and it.get("auto_bucket") != "auto_main":
                    continue
                if req.filter_mode == "auto_watch_high" and it.get("auto_bucket") != "auto_watch_high":
                    continue
                ai_res = it.get("ai_analysis")
                if not isinstance(ai_res, dict):
                    continue
                sug = ai_res.get("suggested_label")
                if sug in HUMAN_LABELS and sug in allowed_set:
                    it["human_label"] = sug
                    it["human_updated_at"] = ts
                    updated += 1
            save_manifest(task_id, manifest)
            stats = compute_manifest_stats(manifest)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "updated_count": updated, "stats": stats})


# ---------------------------------------------------------------------------
# Routes: Pluggable Local External Acoustic Model Scorer (Brouhaha / DNSMOS / Custom)
# ---------------------------------------------------------------------------


def _get_ext_score_state(task_id: str) -> dict[str, Any]:
    with _EXT_SCORE_LOCK:
        st = _EXT_SCORE_STATES.get(task_id)
        if st is None:
            return {
                "running": False,
                "total": 0,
                "done": 0,
                "failed": 0,
                "percent": 0.0,
                "current_file": "",
                "elapsed_sec": 0.0,
                "error": None,
                "stop_requested": False,
            }
        cp = dict(st)
        if cp["running"] and cp.get("_t0"):
            cp["elapsed_sec"] = round(time.monotonic() - cp["_t0"], 1)
        cp.pop("_t0", None)
        return cp


@app.get("/api/external_scorer/config")
def api_get_external_scorer_config() -> JSONResponse:
    return JSONResponse({"config": load_external_scorer_config()})


@app.put("/api/external_scorer/config")
def api_save_external_scorer_config(req: ExternalScorerConfigRequest) -> JSONResponse:
    try:
        saved = save_external_scorer_config(req.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "config": saved})


@app.post("/api/external_scorer/test")
def api_test_external_scorer(req: ExternalScorerTestRequest) -> JSONResponse:
    base_cfg = load_external_scorer_config()
    override = req.model_dump(exclude_none=True)
    task_id = override.pop("task_id", None)
    cfg = {**base_cfg, **override}
    try:
        cfg["timeout_sec"] = max(10, min(600, int(cfg.get("timeout_sec", 120))))
    except (TypeError, ValueError):
        cfg["timeout_sec"] = 120
    try:
        cfg["batch_size"] = max(1, min(512, int(cfg.get("batch_size", 48))))
    except (TypeError, ValueError):
        cfg["batch_size"] = 48

    sample_clip: dict[str, str] | None = None
    if task_id:
        try:
            manifest = load_manifest(task_id)
            src_dir = manifest.get("source_dir", "")
            for rp in manifest.get("items", {}).keys():
                try:
                    ap = resolve_safe_clip_path(src_dir, rp)
                    sample_clip = {"rel_path": rp, "abs_path": str(ap)}
                    break
                except Exception:
                    continue
        except Exception:
            sample_clip = None

    try:
        res = test_external_scorer(cfg, sample_clip=sample_clip)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(res)


def _run_external_score_worker(task_id: str, req: ExternalScoreStartRequest) -> None:
    t0 = time.monotonic()
    try:
        cfg = load_external_scorer_config()
        if cfg.get("mode") == "disabled":
            raise ValueError("外部打分插件尚未启用，请先在「设置 → 外部打分插件」配置并保存。")

        with get_task_lock(task_id):
            manifest = load_manifest(task_id)
            src_dir = manifest["source_dir"]
            raw_items = list(manifest.get("items", {}).values())

        targets: list[dict[str, str]] = []
        for it in raw_items:
            if it.get("error"):
                continue
            if req.song_group and (it.get("song_group") or "") != req.song_group:
                continue
            if req.only_unscored and isinstance(it.get("ext_score"), dict) and it["ext_score"]:
                continue
            if req.filter_mode == "auto_main" and it.get("auto_bucket") != "auto_main":
                continue
            elif req.filter_mode == "auto_watch_high" and it.get("auto_bucket") != "auto_watch_high":
                continue
            elif req.filter_mode == "unreviewed" and it.get("human_label") is not None:
                continue
            rp = str(it.get("rel_path") or "")
            try:
                ap = resolve_safe_clip_path(src_dir, rp)
                targets.append({"rel_path": rp, "abs_path": str(ap)})
            except Exception:
                continue

        total = len(targets)
        with _EXT_SCORE_LOCK:
            _EXT_SCORE_STATES[task_id].update(
                {
                    "total": total,
                    "done": 0,
                    "failed": 0,
                    "percent": 0.0 if total > 0 else 100.0,
                    "current_file": f"共 {total} 条待外部模型打分..." if total else "没有需要打分的切片",
                }
            )

        def _is_cancelled() -> bool:
            with _EXT_SCORE_LOCK:
                return bool(_EXT_SCORE_STATES.get(task_id, {}).get("stop_requested"))

        def _on_batch(batch_scores: dict[str, dict[str, Any]], done_n: int, tot_n: int) -> None:
            if batch_scores:
                with get_task_lock(task_id):
                    latest = load_manifest(task_id)
                    litems = latest.get("items", {})
                    for rp, sc in batch_scores.items():
                        cur = litems.get(rp)
                        if cur is not None:
                            cur["ext_score"] = sc
                    save_manifest(task_id, latest)
            with _EXT_SCORE_LOCK:
                st = _EXT_SCORE_STATES[task_id]
                st["done"] = done_n
                st["percent"] = round((done_n / tot_n) * 100.0, 1) if tot_n > 0 else 100.0
                st["current_file"] = f"已完成 {done_n} / {tot_n} 条"

        failed_n = 0
        if targets:
            _all_sc, failed_n = score_clips_external(
                cfg=cfg,
                task_id=task_id,
                clips=targets,
                on_batch_done=_on_batch,
                cancel_check=_is_cancelled,
            )
            with get_task_lock(task_id):
                latest = load_manifest(task_id)
                apply_triage_to_manifest(latest)
                save_manifest(task_id, latest)

        stopped = _is_cancelled()
        with _EXT_SCORE_LOCK:
            st = _EXT_SCORE_STATES[task_id]
            st.update(
                {
                    "running": False,
                    "failed": failed_n,
                    "percent": 100.0 if not stopped else st["percent"],
                    "current_file": "已手动停止" if stopped else "外部模型打分完成",
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                    "error": None,
                }
            )
    except Exception as exc:
        with _EXT_SCORE_LOCK:
            _EXT_SCORE_STATES[task_id].update(
                {
                    "running": False,
                    "current_file": "外部打分出错",
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                    "error": str(exc),
                }
            )


@app.post("/api/tasks/{task_id}/external_score/start")
def api_start_external_score(task_id: str, req: ExternalScoreStartRequest) -> JSONResponse:
    cfg = load_external_scorer_config()
    if cfg.get("mode") == "disabled":
        raise HTTPException(status_code=400, detail="外部打分插件尚未启用，请先打开右上角「设置 → 外部打分插件」完成配置。")
    try:
        load_manifest(task_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if _get_scan_state(task_id).get("running"):
        raise HTTPException(status_code=409, detail="当前任务正在扫描中，请等待扫描结束后再打分。")

    with _EXT_SCORE_LOCK:
        cur = _EXT_SCORE_STATES.get(task_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="外部声学打分任务已在运行中。")
        _EXT_SCORE_STATES[task_id] = {
            "running": True,
            "total": 0,
            "done": 0,
            "failed": 0,
            "percent": 0.0,
            "current_file": "正在启动本地外部模型...",
            "elapsed_sec": 0.0,
            "error": None,
            "stop_requested": False,
            "_t0": time.monotonic(),
        }

    th = threading.Thread(
        target=_run_external_score_worker,
        args=(task_id, req),
        name=f"ext-score-{task_id}",
        daemon=True,
    )
    th.start()
    return JSONResponse({"ok": True, "job": _get_ext_score_state(task_id)})


@app.post("/api/tasks/{task_id}/external_score/stop")
def api_stop_external_score(task_id: str) -> JSONResponse:
    with _EXT_SCORE_LOCK:
        if task_id in _EXT_SCORE_STATES:
            _EXT_SCORE_STATES[task_id]["stop_requested"] = True
    return JSONResponse({"ok": True, "job": _get_ext_score_state(task_id)})


@app.get("/api/tasks/{task_id}/external_score/status")
def api_external_score_status(task_id: str) -> JSONResponse:
    try:
        manifest = load_manifest(task_id)
        stats = compute_manifest_stats(manifest)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"job": _get_ext_score_state(task_id), "stats": stats})


# ---------------------------------------------------------------------------
# Routes: Separated Vocal Stem Inspector (Reverb / Harmony Pre-Slice Check)
# ---------------------------------------------------------------------------


def _compute_stem_session_stats(session: dict[str, Any]) -> dict[str, Any]:
    items = list(session.get("items", {}).values())
    counts: dict[str, Any] = {
        "total": len(items),
        "total_duration_sec": 0.0,
        "ai_done": 0,
        "keep_clean": 0,
        "caution_partial": 0,
        "reject_dirty": 0,
        "uninspected": 0,
        "keep_clean_sec": 0.0,
        "caution_partial_sec": 0.0,
        "reject_dirty_sec": 0.0,
        "uninspected_sec": 0.0,
    }
    for it in items:
        dur = float(it.get("duration_sec") or 0.0)
        counts["total_duration_sec"] += dur
        ai_v = it.get("ai_verdict")
        if isinstance(ai_v, dict) and ai_v.get("recommendation"):
            counts["ai_done"] += 1
        eff = it.get("manual_decision") or (ai_v.get("recommendation") if isinstance(ai_v, dict) else None)
        if eff in ("keep_clean", "caution_partial", "reject_dirty"):
            counts[eff] += 1
            counts[f"{eff}_sec"] += dur
        else:
            counts["uninspected"] += 1
            counts["uninspected_sec"] += dur
    for k in ("total_duration_sec", "keep_clean_sec", "caution_partial_sec", "reject_dirty_sec", "uninspected_sec"):
        counts[k] = round(float(counts[k]), 1)
    return counts


def _get_stem_work_state(session_id: str) -> dict[str, Any]:
    with _STEM_WORK_LOCK:
        st = _STEM_WORK_STATES.get(session_id)
        if st is None:
            cp = {
                "running": False,
                "phase": None,  # "cpu" | "ai"
                "cancel_requested": False,
                "total": 0,
                "done": 0,
                "failed": 0,
                "percent": 0.0,
                "current_file": "",
                "last_error": None,
                "elapsed_sec": 0.0,
            }
        else:
            cp = dict(st)
            if cp.get("running") and cp.get("_t0"):
                cp["elapsed_sec"] = round(time.monotonic() - cp["_t0"], 1)
            cp.pop("_t0", None)
    if cp.get("phase") == "ai":
        cp["quota"] = get_ai_quota_snapshot(load_ai_config(include_secret=False))
    return cp


def _discover_stem_files(source_dir: Path) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    ext_set = set(AUDIO_STEM_EXTS)
    for root, _dirs, files in os.walk(source_dir):
        rp = Path(root)
        for fn in files:
            if Path(fn).suffix.lower() in ext_set:
                fp = rp / fn
                found.append((fp, fp.relative_to(source_dir).as_posix()))
    found.sort(key=lambda x: natural_sort_key(x[1]))
    return found


def _run_stem_cpu_scan(session_id: str) -> None:
    t0 = time.monotonic()
    try:
        sess = load_stem_session(session_id)
        src_dir = Path(sess["source_dir"])
        if not src_dir.is_dir():
            raise FileNotFoundError(f"干音目录不存在: {src_dir}")

        files = _discover_stem_files(src_dir)
        old_items = sess.get("items", {})
        new_items: dict[str, dict[str, Any]] = {}
        to_scan: list[tuple[Path, str, dict[str, Any] | None]] = []

        total = len(files)
        with _STEM_WORK_LOCK:
            _STEM_WORK_STATES[session_id]["total"] = total

        for fp, rel_p in files:
            prev = old_items.get(rel_p)
            if prev and not prev.get("error"):
                try:
                    st = fp.stat()
                    if (
                        abs(float(prev.get("mtime") or 0.0) - float(st.st_mtime)) < 1e-3
                        and int(prev.get("file_size") or -1) == int(st.st_size)
                    ):
                        new_items[rel_p] = prev
                        continue
                except OSError:
                    pass
            to_scan.append((fp, rel_p, prev))

        with _STEM_WORK_LOCK:
            st = _STEM_WORK_STATES[session_id]
            st["done"] = len(new_items)
            st["percent"] = round((st["done"] / total) * 100.0, 1) if total > 0 else 100.0

        if to_scan:
            workers = min(8, max(2, os.cpu_count() or 4))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fmap = {pool.submit(analyze_stem_cpu, fp, rp): (rp, prev) for fp, rp, prev in to_scan}
                for fut in as_completed(fmap):
                    rp, prev = fmap[fut]
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        rec = {
                            "rel_path": rp,
                            "filename": Path(rp).name,
                            "duration_sec": 0.0,
                            "sample_rate": 0,
                            "channels": 0,
                            "side_mid_db": None,
                            "tail_decay_db": None,
                            "hf_cutoff_hz": 0.0,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    if prev:
                        rec["manual_decision"] = prev.get("manual_decision")
                        rec["ai_verdict"] = prev.get("ai_verdict")
                    new_items[rp] = rec
                    with _STEM_WORK_LOCK:
                        st = _STEM_WORK_STATES[session_id]
                        st["done"] += 1
                        if rec.get("error"):
                            st["failed"] += 1
                        st["current_file"] = rp
                        st["percent"] = round((st["done"] / total) * 100.0, 1) if total > 0 else 100.0

        with stem_session_lock(session_id):
            latest = load_stem_session(session_id)
            latest_items = latest.get("items", {})
            # Preserve any manual_decision / ai_verdict written concurrently during scan
            for rp, rec in new_items.items():
                cur_it = latest_items.get(rp)
                if cur_it:
                    if cur_it.get("manual_decision") is not None:
                        rec["manual_decision"] = cur_it.get("manual_decision")
                    if cur_it.get("ai_verdict") is not None:
                        rec["ai_verdict"] = cur_it.get("ai_verdict")
            latest["items"] = new_items
            save_stem_session(session_id, latest)
        with _STEM_WORK_LOCK:
            st = _STEM_WORK_STATES[session_id]
            st["running"] = False
            st["percent"] = 100.0
            st["current_file"] = "CPU 预扫完成"
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except Exception as exc:
        with _STEM_WORK_LOCK:
            st = _STEM_WORK_STATES[session_id]
            st["running"] = False
            st["last_error"] = str(exc)
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)


def _run_stem_ai_worker(session_id: str, rel_paths: list[str], audio_mode: str, concurrency: int) -> None:
    t0 = time.monotonic()
    try:
        cfg = load_ai_config(include_secret=True)
        sess = load_stem_session(session_id)
        src_dir = sess["source_dir"]
        items_snap = sess.get("items", {})
        results_buf: dict[str, dict[str, Any]] = {}

        def _is_stem_cancelled() -> bool:
            with _STEM_WORK_LOCK:
                return bool(_STEM_WORK_STATES.get(session_id, {}).get("cancel_requested"))

        def _one(rp: str) -> tuple[str, dict[str, Any] | None, str | None, bool]:
            if _is_stem_cancelled():
                return rp, None, None, False
            meta = items_snap.get(rp)
            if not meta:
                return rp, None, "干音不存在", False
            sp = resolve_safe_stem_path(src_dir, rp)
            try:
                res = inspect_separated_stem(
                    sp,
                    rp,
                    meta,
                    cfg,
                    audio_mode=audio_mode,
                    cancel_check=_is_stem_cancelled,
                )
                return rp, res, None, False
            except CancelledByUserError:
                return rp, None, None, False
            except QuotaLimitReachedError as exc:
                with _STEM_WORK_LOCK:
                    if session_id in _STEM_WORK_STATES:
                        _STEM_WORK_STATES[session_id]["cancel_requested"] = True
                return rp, None, str(exc), True

        total = len(rel_paths)
        since_save = 0
        with ThreadPoolExecutor(max_workers=max(1, min(6, concurrency))) as pool:
            futs = [pool.submit(_one, rp) for rp in rel_paths]
            for fut in as_completed(futs):
                cancelled = _is_stem_cancelled()
                rp = ""
                ai_v: dict[str, Any] | None = None
                err_msg: str | None = None
                quota_hit = False
                try:
                    rp, ai_v, err_msg, quota_hit = fut.result()
                except Exception as exc:
                    err_msg = str(exc)

                if ai_v is not None and rp:
                    results_buf[rp] = ai_v
                    since_save += 1

                with _STEM_WORK_LOCK:
                    st = _STEM_WORK_STATES[session_id]
                    if not (cancelled and ai_v is None and err_msg is None):
                        if not quota_hit:
                            st["done"] += 1
                    if err_msg:
                        if not quota_hit:
                            st["failed"] += 1
                        st["last_error"] = err_msg
                    if rp:
                        st["current_file"] = rp
                    st["percent"] = round((st["done"] / total) * 100.0, 1) if total > 0 else 100.0

                if since_save >= 5 and results_buf:
                    flush = dict(results_buf)
                    results_buf.clear()
                    since_save = 0
                    with stem_session_lock(session_id):
                        latest = load_stem_session(session_id)
                        for k, v in flush.items():
                            if k in latest.get("items", {}):
                                latest["items"][k]["ai_verdict"] = v
                        save_stem_session(session_id, latest)

        if results_buf:
            with stem_session_lock(session_id):
                latest = load_stem_session(session_id)
                for k, v in results_buf.items():
                    if k in latest.get("items", {}):
                        latest["items"][k]["ai_verdict"] = v
                save_stem_session(session_id, latest)

        with _STEM_WORK_LOCK:
            st = _STEM_WORK_STATES[session_id]
            st["running"] = False
            st["percent"] = 100.0 if not st.get("cancel_requested") else st["percent"]
            st["current_file"] = "已停止" if st.get("cancel_requested") else "Gemini 验毒完成"
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except Exception as exc:
        with _STEM_WORK_LOCK:
            st = _STEM_WORK_STATES[session_id]
            st["running"] = False
            st["last_error"] = str(exc)
            st["elapsed_sec"] = round(time.monotonic() - t0, 1)


@app.get("/api/stems/sessions")
def api_list_stem_sessions() -> JSONResponse:
    return JSONResponse({"sessions": list_stem_sessions()})


@app.post("/api/stems/sessions")
def api_create_stem_session(req: CreateStemSessionRequest) -> JSONResponse:
    try:
        sess = create_stem_session(source_dir=req.source_dir, name=req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    items_sorted = sorted(sess.get("items", {}).values(), key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))
    return JSONResponse(
        {
            "session": {
                "session_id": sess["session_id"],
                "name": sess["name"],
                "source_dir": sess["source_dir"],
                "updated_at": sess.get("updated_at", ""),
            },
            "items": items_sorted,
            "stats": _compute_stem_session_stats(sess),
            "work": _get_stem_work_state(sess["session_id"]),
        }
    )


@app.get("/api/stems/sessions/{session_id}")
def api_get_stem_session(session_id: str) -> JSONResponse:
    try:
        sess = load_stem_session(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    items_sorted = sorted(sess.get("items", {}).values(), key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))
    return JSONResponse(
        {
            "session": {
                "session_id": sess["session_id"],
                "name": sess["name"],
                "source_dir": sess["source_dir"],
                "updated_at": sess.get("updated_at", ""),
            },
            "items": items_sorted,
            "stats": _compute_stem_session_stats(sess),
            "work": _get_stem_work_state(session_id),
        }
    )


@app.delete("/api/stems/sessions/{session_id}")
def api_delete_stem_session(session_id: str) -> JSONResponse:
    if _get_stem_work_state(session_id).get("running"):
        raise HTTPException(status_code=409, detail="该干音批次正在检测中，请先停止再删除记录。")
    try:
        delete_stem_session(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    with _STEM_WORK_LOCK:
        _STEM_WORK_STATES.pop(session_id, None)
    return JSONResponse({"ok": True})


@app.post("/api/stems/sessions/{session_id}/scan_cpu")
def api_scan_stem_cpu(session_id: str) -> JSONResponse:
    try:
        load_stem_session(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    with _STEM_WORK_LOCK:
        cur = _STEM_WORK_STATES.get(session_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="当前批次正在运行任务。")
        _STEM_WORK_STATES[session_id] = {
            "running": True,
            "phase": "cpu",
            "cancel_requested": False,
            "total": 0,
            "done": 0,
            "failed": 0,
            "percent": 0.0,
            "current_file": "正在索引干音目录...",
            "last_error": None,
            "elapsed_sec": 0.0,
            "_t0": time.monotonic(),
        }
    th = threading.Thread(target=_run_stem_cpu_scan, args=(session_id,), name=f"stem-cpu-{session_id}", daemon=True)
    th.start()
    return JSONResponse({"ok": True, "work": _get_stem_work_state(session_id)})


@app.post("/api/stems/sessions/{session_id}/ai/start")
def api_start_stem_ai(session_id: str, req: StemAiBatchRequest) -> JSONResponse:
    cfg = load_ai_config(include_secret=True)
    if not cfg.get("api_key"):
        raise HTTPException(status_code=400, detail="尚未配置 Gemini API Key，请先打开右上角「⚙ 设置」。")
    audio_mode = req.audio_mode if req.audio_mode in ("smart_digest", "full_track") else "smart_digest"
    try:
        sess = load_stem_session(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    items_map = sess.get("items", {})
    if not items_map:
        raise HTTPException(status_code=400, detail="请先点击「1. CPU 物理预扫」建立索引。")

    if req.rel_paths:
        target_rels = [rp for rp in req.rel_paths if rp in items_map and not items_map[rp].get("error")]
    else:
        target_rels = [
            str(it["rel_path"])
            for it in sorted(items_map.values(), key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))
            if not it.get("error") and (not req.skip_analyzed or not it.get("ai_verdict"))
        ]

    if not target_rels:
        raise HTTPException(status_code=400, detail="没有需要 Gemini 检测的干音（全部已检或含错）。")

    with _STEM_WORK_LOCK:
        cur = _STEM_WORK_STATES.get(session_id)
        if cur and cur.get("running"):
            raise HTTPException(status_code=409, detail="当前批次已有任务在运行。")
        _STEM_WORK_STATES[session_id] = {
            "running": True,
            "phase": "ai",
            "cancel_requested": False,
            "total": len(target_rels),
            "done": 0,
            "failed": 0,
            "percent": 0.0,
            "current_file": "正在准备音频并调用 Gemini...",
            "last_error": None,
            "elapsed_sec": 0.0,
            "_t0": time.monotonic(),
        }

    th = threading.Thread(
        target=_run_stem_ai_worker,
        args=(session_id, target_rels, audio_mode, req.concurrency),
        name=f"stem-ai-{session_id}",
        daemon=True,
    )
    th.start()
    return JSONResponse({"ok": True, "work": _get_stem_work_state(session_id)})


@app.post("/api/stems/sessions/{session_id}/ai/stop")
def api_stop_stem_ai(session_id: str) -> JSONResponse:
    with _STEM_WORK_LOCK:
        if session_id in _STEM_WORK_STATES:
            _STEM_WORK_STATES[session_id]["cancel_requested"] = True
    return JSONResponse({"ok": True, "work": _get_stem_work_state(session_id)})


@app.get("/api/stems/sessions/{session_id}/status")
def api_stem_status(session_id: str, since_updated_at: str = Query(default="")) -> JSONResponse:
    try:
        sess = load_stem_session(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    updated_at = str(sess.get("updated_at") or "")
    changed = (not since_updated_at) or (updated_at != since_updated_at)
    payload: dict[str, Any] = {
        "work": _get_stem_work_state(session_id),
        "updated_at": updated_at,
        "changed": changed,
    }
    if changed:
        payload["stats"] = _compute_stem_session_stats(sess)
        payload["items"] = sorted(
            sess.get("items", {}).values(), key=lambda x: natural_sort_key(str(x.get("rel_path") or ""))
        )
    return JSONResponse(payload)


@app.post("/api/stems/sessions/{session_id}/decision")
def api_stem_decision(session_id: str, req: StemDecisionRequest) -> JSONResponse:
    if req.manual_decision is not None and req.manual_decision not in ("keep_clean", "caution_partial", "reject_dirty"):
        raise HTTPException(status_code=400, detail="非法的干音判定状态。")
    try:
        with stem_session_lock(session_id):
            sess = load_stem_session(session_id)
            items = sess.get("items", {})
            updated = 0
            for rp in req.rel_paths:
                if rp in items:
                    items[rp]["manual_decision"] = req.manual_decision
                    updated += 1
            save_stem_session(session_id, sess)
            stats = _compute_stem_session_stats(sess)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse({"ok": True, "updated_count": updated, "stats": stats})


@app.get("/api/stems/sessions/{session_id}/audio")
def api_stream_stem_audio(
    session_id: str,
    rel_path: str = Query(...),
    mode: str = Query(default="original"),
):
    try:
        sess = load_stem_session(session_id)
        safe_path = resolve_safe_stem_path(sess["source_dir"], rel_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if mode == "digest":
        try:
            wav_bytes, _segs = extract_stem_digest_wav(safe_path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"生成干音摘要音频失败: {exc}") from exc
        return Response(content=wav_bytes, media_type="audio/wav")

    ext_media = {
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".mp3": "audio/mpeg",
    }.get(safe_path.suffix.lower(), "application/octet-stream")
    return FileResponse(str(safe_path), media_type=ext_media)


@app.post("/api/stems/sessions/{session_id}/export_clean")
def api_export_clean_stems(session_id: str, req: StemExportCleanRequest) -> JSONResponse:
    """
    100% non-destructive copy of clean separated vocal stems into a dedicated folder,
    along with a clean_stems_report.csv & .json so user can slice only dry vocals.
    """
    try:
        sess = load_stem_session(session_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    src_root = Path(sess["source_dir"]).resolve()
    items = sorted(sess.get("items", {}).values(), key=lambda x: natural_sort_key(str(x.get("rel_path") or "")))

    allowed_decisions = {"keep_clean"}
    if req.include_caution:
        allowed_decisions.add("caution_partial")

    chosen: list[dict[str, Any]] = []
    for it in items:
        if it.get("error"):
            continue
        ai_rec = (it.get("ai_verdict") or {}).get("recommendation") if isinstance(it.get("ai_verdict"), dict) else None
        eff = it.get("manual_decision") or ai_rec
        if req.only_confirmed:
            if eff in allowed_decisions:
                chosen.append(it)
        else:
            if eff is None or eff in allowed_decisions:
                chosen.append(it)

    if not chosen:
        raise HTTPException(status_code=400, detail="没有符合导出条件的干音文件。")

    if req.target_dir.strip():
        out_dir = Path(req.target_dir.strip().strip('"').strip("'")).expanduser().resolve()
    else:
        ensure_workspace_dirs()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = EXPORTS_DIR / f"clean_stems_{session_id}_{ts}"
        suffix = 2
        while out_dir.exists():
            out_dir = EXPORTS_DIR / f"clean_stems_{session_id}_{ts}_{suffix}"
            suffix += 1

    if out_dir == src_root or out_dir.is_relative_to(src_root):
        raise HTTPException(
            status_code=400,
            detail="输出目录不能与源干音目录相同或位于其子目录内（否则下次扫描会把复制出的文件当成重复干音）。请选择独立文件夹或留空默认输出至 exports/。",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    planned_copies: list[tuple[Path, Path]] = []
    for it in chosen:
        src_f = resolve_safe_stem_path(sess["source_dir"], it["rel_path"])
        dst_f = (out_dir / it["rel_path"]).resolve()
        if not dst_f.is_relative_to(out_dir):
            continue
        if dst_f.exists():
            raise HTTPException(
                status_code=409,
                detail=f"目标目录中已存在同名文件（拒绝静默覆盖）：{dst_f.name}。请更换空目录或留空默认输出。",
            )
        planned_copies.append((src_f, dst_f))

    copied = 0
    for src_f, dst_f in planned_copies:
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
        copied += 1

    csv_path = out_dir / "clean_stems_report.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rel_path", "duration_sec", "side_mid_db", "tail_decay_db", "ai_recommendation", "reverb", "harmony", "bgm", "manual_decision", "summary"])
        for it in chosen:
            av = it.get("ai_verdict") or {}
            writer.writerow([
                _csv_safe_cell(it.get("rel_path")),
                it.get("duration_sec"),
                it.get("side_mid_db"),
                it.get("tail_decay_db"),
                _csv_safe_cell(av.get("recommendation", "")),
                _csv_safe_cell(av.get("reverb_level", "")),
                _csv_safe_cell(av.get("harmony_level", "")),
                _csv_safe_cell(av.get("bgm_bleed", "")),
                _csv_safe_cell(it.get("manual_decision") or ""),
                _csv_safe_cell(av.get("summary", "")),
            ])

    return JSONResponse(
        {
            "ok": True,
            "output_dir": str(out_dir),
            "copied_count": copied,
            "total_duration_sec": round(sum(float(it.get("duration_sec") or 0.0) for it in chosen), 1),
        }
    )


# ---------------------------------------------------------------------------
# Routes: Dataset Health Dashboard & Stratified Pack Exporter (Module 6)
# ---------------------------------------------------------------------------


def _get_packer_state() -> dict[str, Any]:
    with _PACKER_LOCK:
        cp = dict(_PACKER_STATE)
        if cp.get("running") and cp.get("_t0"):
            cp["elapsed_sec"] = round(time.monotonic() - cp["_t0"], 1)
        cp.pop("_t0", None)
        return cp


def _run_packer_export_worker(raw_cfg: dict[str, Any]) -> None:
    t0 = time.monotonic()

    def _on_progress(done: int, total: int, cur_file: str) -> None:
        with _PACKER_LOCK:
            _PACKER_STATE["done"] = done
            _PACKER_STATE["total"] = total
            _PACKER_STATE["current_file"] = cur_file
            _PACKER_STATE["percent"] = round((done / total) * 100.0, 1) if total > 0 else 100.0

    try:
        res = run_pack_export(raw_cfg, progress_cb=_on_progress)
        with _PACKER_LOCK:
            _PACKER_STATE["running"] = False
            _PACKER_STATE["percent"] = 100.0
            _PACKER_STATE["current_file"] = "打包导出完成"
            _PACKER_STATE["result"] = res
            _PACKER_STATE["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except Exception as exc:
        with _PACKER_LOCK:
            _PACKER_STATE["running"] = False
            _PACKER_STATE["error"] = str(exc)
            _PACKER_STATE["elapsed_sec"] = round(time.monotonic() - t0, 1)


@app.get("/api/packer/sources")
def api_packer_sources() -> JSONResponse:
    return JSONResponse(list_packer_sources())


@app.post("/api/packer/preview")
def api_packer_preview(req: PackerConfigRequest) -> JSONResponse:
    try:
        raw_cfg = {"source": req.source, "filters": req.filters, "sampling": req.sampling}
        result = plan_pack(raw_cfg, include_records=False)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/api/packer/export/run")
def api_packer_export_run(req: PackerConfigRequest) -> JSONResponse:
    with _PACKER_LOCK:
        if _PACKER_STATE.get("running"):
            raise HTTPException(status_code=409, detail="正在执行按需打包导出，请等待当前任务完成。")
        _PACKER_STATE.clear()
        _PACKER_STATE.update(
            {
                "running": True,
                "total": 0,
                "done": 0,
                "percent": 0.0,
                "current_file": "正在执行同步打包导出...",
                "error": None,
                "result": None,
                "elapsed_sec": 0.0,
                "_t0": time.monotonic(),
            }
        )
    t0 = time.monotonic()
    try:
        raw_cfg = {"source": req.source, "filters": req.filters, "sampling": req.sampling}
        res = run_pack_export(raw_cfg)
        with _PACKER_LOCK:
            _PACKER_STATE["running"] = False
            _PACKER_STATE["percent"] = 100.0
            _PACKER_STATE["current_file"] = "打包导出完成"
            _PACKER_STATE["result"] = res
            _PACKER_STATE["elapsed_sec"] = round(time.monotonic() - t0, 1)
    except FileNotFoundError as exc:
        with _PACKER_LOCK:
            _PACKER_STATE["running"] = False
            _PACKER_STATE["error"] = str(exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        with _PACKER_LOCK:
            _PACKER_STATE["running"] = False
            _PACKER_STATE["error"] = str(exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        with _PACKER_LOCK:
            _PACKER_STATE["running"] = False
            _PACKER_STATE["error"] = str(exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return JSONResponse(res)


@app.post("/api/packer/export/start")
def api_packer_export_start(req: PackerConfigRequest) -> JSONResponse:
    raw_cfg = {"source": req.source, "filters": req.filters, "sampling": req.sampling}
    # Validate quickly before launching background thread
    try:
        preview = plan_pack(raw_cfg, include_records=False)
        if preview["selected_train_summary"]["overview"]["count"] == 0:
            raise ValueError("当前过滤与抽样条件下没有可导出的训练切片，请检查数据源或放宽过滤条件。")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _PACKER_LOCK:
        if _PACKER_STATE.get("running"):
            raise HTTPException(status_code=409, detail="正在执行按需打包导出，请等待当前任务完成。")
        _PACKER_STATE.clear()
        _PACKER_STATE.update(
            {
                "running": True,
                "total": 0,
                "done": 0,
                "percent": 0.0,
                "current_file": "正在准备抽样与打包目录...",
                "error": None,
                "result": None,
                "elapsed_sec": 0.0,
                "_t0": time.monotonic(),
            }
        )
    th = threading.Thread(
        target=_run_packer_export_worker,
        args=(raw_cfg,),
        name="packer-export",
        daemon=True,
    )
    th.start()
    return JSONResponse({"ok": True, "export": _get_packer_state()})


@app.get("/api/packer/export/status")
def api_packer_export_status() -> JSONResponse:
    return JSONResponse({"export": _get_packer_state()})


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    ensure_workspace_dirs()
    host = (os.environ.get("AUDIO_STUDIO_HOST") or os.environ.get("RVC_STUDIO_HOST") or "127.0.0.1").strip()
    raw_port = (os.environ.get("AUDIO_STUDIO_PORT") or os.environ.get("RVC_STUDIO_PORT") or "8000").strip()
    try:
        port = int(raw_port)
        if not (1 <= port <= 65535):
            raise ValueError("port out of range")
    except ValueError:
        port = 8000
    print("=" * 64)
    print("  Audio Dataset Studio 已启动")
    print(f"  访问地址: http://{host}:{port}")
    print("=" * 64)
    uvicorn.run(app, host=host, port=port, log_level="info")
