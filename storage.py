"""
Task persistence and external CSV association for Audio Dataset Studio.
100% non-destructive: never moves, modifies, or deletes source WAV files.
All file I/O explicitly uses UTF-8 for Windows Chinese path & text safety.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _is_dir_writable(path: Path, retries: int = 3) -> bool:
    for attempt in range(max(1, retries)):
        probe: Path | None = None
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".write_test_{os.getpid()}_{uuid.uuid4().hex}.tmp"
            probe.write_text("ok", encoding="utf-8")
            for _ in range(3):
                try:
                    probe.unlink(missing_ok=True)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                probe.unlink(missing_ok=True)
            return True
        except Exception:
            if probe is not None:
                try:
                    probe.unlink(missing_ok=True)
                except OSError:
                    pass
            if attempt + 1 < retries:
                time.sleep(0.05)
    return False


def _resolve_resource_dir() -> Path:
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _resolve_data_dir() -> Path:
    override = (os.environ.get("AUDIO_STUDIO_DATA_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if not is_frozen():
        return Path(__file__).resolve().parent
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "AudioDatasetStudio").resolve()
    if os.name == "nt":
        exe_dir = Path(sys.executable).resolve().parent
        # Prefer exe_dir if it already stores portable data or has an explicit .portable marker
        if (exe_dir / "projects").is_dir() or (exe_dir / ".portable").is_file():
            if _is_dir_writable(exe_dir, retries=4):
                return exe_dir
        elif not (exe_dir / ".installed").is_file() and _is_dir_writable(exe_dir, retries=3):
            return exe_dir
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return (base / "AudioDatasetStudio").resolve()
    xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return (base / "audio-dataset-studio").resolve()


RESOURCE_DIR = _resolve_resource_dir()
BASE_DIR = _resolve_data_dir()
PROJECTS_DIR = BASE_DIR / "projects"
EXPORTS_DIR = BASE_DIR / "exports"
STEM_SESSIONS_DIR = PROJECTS_DIR / "stem_sessions"
AI_CONFIG_PATH = PROJECTS_DIR / "ai_config.json"
AI_USAGE_PATH = PROJECTS_DIR / "ai_usage.json"
UI_PREFS_PATH = PROJECTS_DIR / "ui_prefs.json"
EXTERNAL_SCORER_CONFIG_PATH = PROJECTS_DIR / "external_scorer.json"

DEFAULT_EXTERNAL_SCORER_CONFIG: dict[str, Any] = {
    "mode": "disabled",          # "disabled" | "cli_script" | "http_json"
    "name": "本地自定义声学模型",
    "command": "python scorers/example_scorer.py",
    "endpoint_url": "http://127.0.0.1:8123/score",
    "timeout_sec": 120,
    "batch_size": 48,
    "extra_args": "",
}

AUDIO_STEM_EXTS = (".wav", ".flac", ".ogg", ".mp3")
IMAGE_WALLPAPER_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")

DEFAULT_UI_PREFS: dict[str, Any] = {
    "theme": "dark",          # "dark" | "light" | "warm" | "oled"
    "bg_image_path": "",
    "bg_overlay": 68,         # 20..92 (%)
    "card_opacity": 86,       # 55..98 (%)
    "glass_blur": 14,         # 0..24 (px)
    "bg_fit": "cover",        # "cover" | "contain"
}

DEFAULT_AI_CONFIG: dict[str, Any] = {
    "protocol": "gemini_decisions",  # "gemini_decisions" | "gemini_native" | "openai_compat"
    "base_url": "https://generativelanguage.googleapis.com",
    "api_key": "",
    "model": "gemini-decision-2",
    "proxy_url": "",
    "timeout_sec": 90,
    "reverb_reject_threshold": 0.85,
    # Google AI Studio Free Tier defaults for Gemini Decision 2 / 1 (0 = unlimited)
    "rpm_limit": 200,
    "tpm_limit": 50000,
    "rpd_limit": 10000,
}

HUMAN_LABELS = (
    "A_主力",
    "B_备选",
    "C_干净高音",
    "Trash_淘汰",
)

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "min_duration_sec": 1.0,
    "max_duration_sec": 12.0,
    "max_clip_run_limit": 3,
    "min_active_vocal_ratio": 0.60,
    "enable_hf_triage": True,
    "min_hf_cutoff_hz": 11500.0,
    "max_hf_cutoff_hz": 0.0,  # 0 = no upper limit
    "max_pc": 2.6,
    "high_f0_mode": "auto_semitone",  # "auto_semitone" | "manual_hz"
    "high_f0_semitone_offset": 4.0,
    "high_f0_hz": 370.0,
    # Mono DSP reverb/echo quarantine (OFF by default -> flag/highlight only until user enables)
    "enable_reverb_triage": False,
    "max_reverb_risk_score": 60.0,
    # Optional local external acoustic model (Brouhaha C50 / DNSMOS / custom) quarantine (OFF by default)
    "enable_ext_score_triage": False,
    "min_ext_c50_db": 10.0,
    "max_ext_bad_score": 0.65,
}

DEFAULT_REVIEW_CURSOR: dict[str, str] = {
    "filter_mode": "auto_main_unreviewed",
    "sort_mode": "rel_path",
    "selected_group": "",
    "search": "",
    "current_rel_path": "",
}

MAX_UNDO_STACK = 200

_TASK_LOCKS: dict[str, threading.RLock] = {}
_GLOBAL_LOCK = threading.RLock()
_CACHE_LOCK = threading.RLock()
_MANIFEST_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}
_TASK_SOURCE_DIR_CACHE: dict[str, str] = {}
_TASK_ANCHORS_CACHE: dict[str, list[str]] = {}


def invalidate_manifest_cache(task_id: str) -> None:
    with _CACHE_LOCK:
        _MANIFEST_CACHE.pop(task_id, None)
        _TASK_SOURCE_DIR_CACHE.pop(task_id, None)
        _TASK_ANCHORS_CACHE.pop(task_id, None)


def ensure_workspace_dirs() -> None:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    STEM_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def get_task_lock(task_id: str) -> threading.RLock:
    with _GLOBAL_LOCK:
        lock = _TASK_LOCKS.get(task_id)
        if lock is None:
            lock = threading.RLock()
            _TASK_LOCKS[task_id] = lock
        return lock


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


_WIN_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def sanitize_task_id(raw_id: str, fallback_name: str = "") -> str:
    candidate = (raw_id or "").strip()
    if not candidate:
        ascii_only = re.sub(r"[^A-Za-z0-9_-]+", "_", fallback_name.strip()).strip("_")
        if ascii_only:
            candidate = ascii_only[:40]
        else:
            candidate = f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", candidate).strip("_")
    if not cleaned:
        raise ValueError("任务 ID 不能为空，请使用英文字母、数字、下划线或连字符。")
    if cleaned.upper() in _WIN_RESERVED_NAMES:
        cleaned = f"t_{cleaned}"
    return cleaned[:64]


def validate_task_id(task_id: str) -> str:
    if not task_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", task_id):
        raise ValueError("非法的任务 ID。")
    if task_id.upper() in _WIN_RESERVED_NAMES:
        raise ValueError("非法的任务 ID（Windows 系统保留名称）。")
    return task_id


def task_dir(task_id: str) -> Path:
    validate_task_id(task_id)
    return PROJECTS_DIR / task_id


def manifest_path(task_id: str) -> Path:
    return task_dir(task_id) / "manifest.json"


def manifest_backup_path(task_id: str) -> Path:
    return task_dir(task_id) / "manifest.bak.json"


def project_state_path(task_id: str) -> Path:
    return task_dir(task_id) / "project.json"


def _finite_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def normalize_thresholds(raw: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = dict(DEFAULT_THRESHOLDS)
    if not isinstance(raw, dict) or not raw:
        return merged
    float_keys = (
        "min_duration_sec",
        "max_duration_sec",
        "min_active_vocal_ratio",
        "min_hf_cutoff_hz",
        "max_hf_cutoff_hz",
        "max_pc",
        "high_f0_hz",
        "high_f0_semitone_offset",
        "max_reverb_risk_score",
        "min_ext_c50_db",
        "max_ext_bad_score",
    )
    for key in float_keys:
        if key in raw and raw[key] is not None:
            merged[key] = _finite_float(raw[key], float(merged[key]))
    for bkey in ("enable_hf_triage", "enable_reverb_triage", "enable_ext_score_triage"):
        if bkey in raw and raw[bkey] is not None:
            merged[bkey] = bool(raw[bkey])
    if "max_clip_run_limit" in raw and raw["max_clip_run_limit"] is not None and not isinstance(raw["max_clip_run_limit"], bool):
        try:
            merged["max_clip_run_limit"] = max(1, min(1000, int(raw["max_clip_run_limit"])))
        except (TypeError, ValueError):
            pass
    mode = str(raw.get("high_f0_mode") or "").strip()
    if mode in ("auto_semitone", "manual_hz"):
        merged["high_f0_mode"] = mode
    else:
        # Legacy manifest migration: if user customized high_f0_hz away from 370, keep manual; else auto M+4
        if raw.get("high_f0_hz") is not None and abs(float(merged["high_f0_hz"]) - 370.0) > 1e-3:
            merged["high_f0_mode"] = "manual_hz"
        else:
            merged["high_f0_mode"] = "auto_semitone"
    merged["min_duration_sec"] = max(0.1, min(30.0, float(merged["min_duration_sec"])))
    merged["max_duration_sec"] = max(merged["min_duration_sec"] + 0.5, min(120.0, float(merged["max_duration_sec"])))
    merged["min_active_vocal_ratio"] = max(0.0, min(1.0, float(merged["min_active_vocal_ratio"])))
    merged["min_hf_cutoff_hz"] = max(0.0, min(24000.0, float(merged["min_hf_cutoff_hz"])))
    merged["max_hf_cutoff_hz"] = max(0.0, min(24000.0, float(merged["max_hf_cutoff_hz"])))
    merged["max_pc"] = max(0.0, min(20.0, float(merged["max_pc"])))
    merged["high_f0_semitone_offset"] = max(-12.0, min(24.0, float(merged["high_f0_semitone_offset"])))
    merged["high_f0_hz"] = max(80.0, min(1200.0, float(merged["high_f0_hz"])))
    merged["max_reverb_risk_score"] = max(15.0, min(98.0, float(merged["max_reverb_risk_score"])))
    merged["min_ext_c50_db"] = max(-10.0, min(40.0, float(merged["min_ext_c50_db"])))
    merged["max_ext_bad_score"] = max(0.05, min(0.99, float(merged["max_ext_bad_score"])))
    return merged


def normalize_review_cursor(raw: dict[str, Any] | None) -> dict[str, str]:
    cur = dict(DEFAULT_REVIEW_CURSOR)
    if not isinstance(raw, dict):
        return cur
    for key in cur:
        val = raw.get(key)
        if val is not None:
            cur[key] = str(val)
    return cur


def normalize_undo_stack(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for entry in raw[-MAX_UNDO_STACK:]:
        if not isinstance(entry, dict):
            continue
        rel_path = str(entry.get("rel_path") or "").strip()
        if not rel_path:
            continue
        prev_label = entry.get("prev_label")
        new_label = entry.get("new_label")
        if prev_label is not None and prev_label not in HUMAN_LABELS:
            prev_label = None
        if new_label is not None and new_label not in HUMAN_LABELS:
            new_label = None
        cleaned.append(
            {
                "rel_path": rel_path,
                "prev_label": prev_label,
                "new_label": new_label,
                "updated_at": str(entry.get("updated_at") or ""),
            }
        )
    return cleaned


def _replace_with_retry(src: Path, dst: Path, retries: int = 4) -> None:
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(0.03 * (attempt + 1))


def _snapshot_manifest(data: dict[str, Any]) -> dict[str, Any]:
    """Return an isolated snapshot so readers never share mutable dicts with _MANIFEST_CACHE."""
    snap = dict(data)
    if isinstance(data.get("thresholds"), dict):
        snap["thresholds"] = dict(data["thresholds"])
    if isinstance(data.get("review_cursor"), dict):
        snap["review_cursor"] = dict(data["review_cursor"])
    if isinstance(data.get("anchors"), list):
        snap["anchors"] = list(data["anchors"])
    items = data.get("items")
    if isinstance(items, dict):
        snap["items"] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in items.items()}
    else:
        snap["items"] = {}
    return snap


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
    backup_path: Path | None = None,
    compact: bool = False,
) -> None:
    """
    Crash-safe atomic write:
    1) Optionally snapshot current file to backup_path (e.g., manifest.bak.json) via
       zero-copy NTFS hardlink + atomic replace (fallback shutil.copy2 on non-hardlink FS)
    2) Write UTF-8 JSON to unique temp file, flush & fsync
    3) Atomically replace target via os.replace()
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup_path is not None and path.is_file():
        bak_tmp = backup_path.parent / f".{backup_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            try:
                os.link(path, bak_tmp)
            except OSError:
                shutil.copy2(path, bak_tmp)
            _replace_with_retry(bak_tmp, backup_path)
        finally:
            try:
                bak_tmp.unlink(missing_ok=True)
            except OSError:
                pass

    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _replace_with_retry(tmp_path, path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def load_manifest(task_id: str) -> dict[str, Any]:
    path = manifest_path(task_id)
    bak_path = manifest_backup_path(task_id)
    if not path.is_file() and not bak_path.is_file():
        raise FileNotFoundError(f"任务不存在: {task_id}")
    with get_task_lock(task_id):
        cur_stat: os.stat_result | None = None
        if path.is_file():
            try:
                cur_stat = path.stat()
            except OSError:
                cur_stat = None

        if cur_stat is not None:
            with _CACHE_LOCK:
                cached = _MANIFEST_CACHE.get(task_id)
            if cached is not None and cached[0] == cur_stat.st_mtime_ns and cached[1] == cur_stat.st_size:
                return _snapshot_manifest(cached[2])

        data: dict[str, Any] | None = None
        primary_corrupt = False
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    data = loaded
                else:
                    primary_corrupt = True
            except Exception:
                primary_corrupt = True
                data = None
        if data is None and bak_path.is_file():
            # Quarantine corrupt primary file before fallback so next save cannot overwrite backup with corrupt JSON
            if primary_corrupt and path.is_file():
                try:
                    corrupt_dst = path.with_name(f"manifest.corrupt.{uuid.uuid4().hex[:8]}.json")
                    os.replace(path, corrupt_dst)
                except OSError:
                    pass
            try:
                with open(bak_path, "r", encoding="utf-8") as fh:
                    loaded_bak = json.load(fh)
                if isinstance(loaded_bak, dict):
                    data = loaded_bak
            except Exception:
                data = None
            cur_stat = None
        if data is None:
            raise FileNotFoundError(f"任务文件损坏且无可用备份: {task_id}")

        raw_thresholds = data.get("thresholds")
        data["_needs_adaptive_retriage"] = not isinstance(raw_thresholds, dict) or "high_f0_mode" not in raw_thresholds
        data["thresholds"] = normalize_thresholds(raw_thresholds if isinstance(raw_thresholds, dict) else None)
        if not isinstance(data.get("anchors"), list):
            data["anchors"] = []
        data["review_cursor"] = normalize_review_cursor(data.get("review_cursor"))
        if not isinstance(data.get("items"), dict):
            data["items"] = {}
        data.setdefault("external_csv", "")

        snap = _snapshot_manifest(data)
        with _CACHE_LOCK:
            if cur_stat is not None:
                _MANIFEST_CACHE[task_id] = (cur_stat.st_mtime_ns, cur_stat.st_size, snap)
            if snap.get("source_dir"):
                _TASK_SOURCE_DIR_CACHE[task_id] = str(snap["source_dir"])
        return _snapshot_manifest(snap)


def save_manifest(task_id: str, data: dict[str, Any]) -> dict[str, Any]:
    path = manifest_path(task_id)
    bak_path = manifest_backup_path(task_id)
    with get_task_lock(task_id):
        to_save = _snapshot_manifest(data)
        to_save.pop("_needs_adaptive_retriage", None)
        to_save["updated_at"] = now_iso()
        try:
            _atomic_write_json(path, to_save, backup_path=bak_path, compact=True)
        except Exception:
            with _CACHE_LOCK:
                _MANIFEST_CACHE.pop(task_id, None)
            raise
        try:
            st = path.stat()
            with _CACHE_LOCK:
                _MANIFEST_CACHE[task_id] = (st.st_mtime_ns, st.st_size, to_save)
                if to_save.get("source_dir"):
                    _TASK_SOURCE_DIR_CACHE[task_id] = str(to_save["source_dir"])
        except OSError:
            with _CACHE_LOCK:
                _MANIFEST_CACHE.pop(task_id, None)
    return _snapshot_manifest(to_save)


def get_task_source_dir(task_id: str) -> str:
    """
    Lock-free cached lookup of a task's source_dir for high-frequency audio streaming.
    Never blocks on get_task_lock(task_id) once warm, preventing label saves from stalling playback.
    """
    tid = validate_task_id(task_id)
    with _CACHE_LOCK:
        cached = _TASK_SOURCE_DIR_CACHE.get(tid)
    if cached:
        return cached
    manifest = load_manifest(tid)
    src = str(manifest.get("source_dir") or "")
    if not src:
        raise FileNotFoundError(f"任务源目录未配置: {tid}")
    return src


def get_task_anchors(task_id: str) -> list[str]:
    """
    Lock-free cached lookup of a task's golden anchor WAV paths for instant anchor playback.
    """
    tid = validate_task_id(task_id)
    with _CACHE_LOCK:
        cached = _TASK_ANCHORS_CACHE.get(tid)
    if cached is not None:
        return list(cached)
    pstate = load_project_state(tid)
    anchors = list(pstate.get("anchors") or [])
    with _CACHE_LOCK:
        _TASK_ANCHORS_CACHE[tid] = list(anchors)
    return anchors


def load_project_state(task_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Load persistent UI/session resume state from projects/<task_id>/project.json:
    queue filters, review cursor, golden anchors, and undo history stack.
    Automatically bootstraps from manifest.json on legacy tasks.
    """
    ppath = project_state_path(task_id)
    with get_task_lock(task_id):
        raw: dict[str, Any] | None = None
        if ppath.is_file():
            try:
                with open(ppath, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    raw = loaded
            except Exception:
                raw = None
            if raw is None:
                try:
                    os.replace(ppath, ppath.with_name(f"project.corrupt.{uuid.uuid4().hex[:8]}.json"))
                except OSError:
                    pass

        if raw is None:
            m = manifest if manifest is not None else load_manifest(task_id)
            state: dict[str, Any] = {
                "version": 1,
                "task_id": task_id,
                "updated_at": now_iso(),
                "review_cursor": normalize_review_cursor(m.get("review_cursor")),
                "anchors": list(m.get("anchors") or []),
                "undo_stack": [],
            }
            _atomic_write_json(ppath, state)
            with _CACHE_LOCK:
                _TASK_ANCHORS_CACHE[task_id] = list(state["anchors"])
            return state

        loaded = {
            "version": int(raw.get("version") or 1),
            "task_id": task_id,
            "updated_at": str(raw.get("updated_at") or now_iso()),
            "review_cursor": normalize_review_cursor(raw.get("review_cursor")),
            "anchors": list(raw.get("anchors") or []),
            "undo_stack": normalize_undo_stack(raw.get("undo_stack")),
        }
        with _CACHE_LOCK:
            _TASK_ANCHORS_CACHE[task_id] = list(loaded["anchors"])
        return loaded


def save_project_state(task_id: str, state: dict[str, Any]) -> dict[str, Any]:
    ppath = project_state_path(task_id)
    with get_task_lock(task_id):
        clean: dict[str, Any] = {
            "version": 1,
            "task_id": task_id,
            "updated_at": now_iso(),
            "review_cursor": normalize_review_cursor(state.get("review_cursor")),
            "anchors": list(state.get("anchors") or []),
            "undo_stack": normalize_undo_stack(state.get("undo_stack")),
        }
        _atomic_write_json(ppath, clean)
        with _CACHE_LOCK:
            _TASK_ANCHORS_CACHE[task_id] = list(clean["anchors"])
    return clean


def create_task(
    name: str,
    source_dir: str,
    task_id: str = "",
    external_csv: str = "",
) -> dict[str, Any]:
    ensure_workspace_dirs()
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("任务名称不能为空。")

    src_str = (source_dir or "").strip().strip('"').strip("'")
    if not src_str:
        raise ValueError("本地切片源目录不能为空。")
    src_path = Path(src_str).expanduser().resolve()
    if not src_path.is_dir():
        raise ValueError(f"源目录不存在或不是文件夹: {src_path}")

    csv_str = (external_csv or "").strip().strip('"').strip("'")
    if csv_str:
        csv_path = Path(csv_str).expanduser().resolve()
        if not csv_path.is_file():
            raise ValueError(f"外部 manifest.csv 不存在: {csv_path}")
        csv_str = str(csv_path)

    with _GLOBAL_LOCK:
        tid = sanitize_task_id(task_id, fallback_name=clean_name)
        tdir = task_dir(tid)
        if (tdir / "manifest.json").exists():
            raise ValueError(f"任务 ID 已存在: {tid}，请换一个任务 ID。")

        now = now_iso()
        manifest: dict[str, Any] = {
            "version": 1,
            "task_id": tid,
            "name": clean_name,
            "source_dir": str(src_path),
            "external_csv": csv_str,
            "created_at": now,
            "updated_at": now,
            "thresholds": dict(DEFAULT_THRESHOLDS),
            "anchors": [],
            "review_cursor": dict(DEFAULT_REVIEW_CURSOR),
            "items": {},
        }
        save_manifest(tid, manifest)
        save_project_state(
            tid,
            {
                "review_cursor": dict(DEFAULT_REVIEW_CURSOR),
                "anchors": [],
                "undo_stack": [],
            },
        )
        return manifest


def delete_task(task_id: str) -> None:
    """Delete only the task's project metadata folder. Never touches source WAVs."""
    tdir = task_dir(task_id)
    if not tdir.exists():
        raise FileNotFoundError(f"任务不存在: {task_id}")
    with get_task_lock(task_id):
        shutil.rmtree(tdir)
        invalidate_manifest_cache(task_id)


def list_tasks() -> list[dict[str, Any]]:
    ensure_workspace_dirs()
    tasks: list[dict[str, Any]] = []
    for entry in sorted(PROJECTS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        mpath = entry / "manifest.json"
        if not mpath.is_file():
            continue
        try:
            data = load_manifest(entry.name)
        except Exception:
            continue
        items = data.get("items", {})
        a_dur = sum(
            float(it.get("duration_sec") or 0.0)
            for it in items.values()
            if it.get("human_label") == "A_主力"
        )
        reviewed = sum(1 for it in items.values() if it.get("human_label"))
        tasks.append(
            {
                "task_id": data["task_id"],
                "name": data.get("name", data["task_id"]),
                "source_dir": data.get("source_dir", ""),
                "external_csv": data.get("external_csv", ""),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "total_count": len(items),
                "reviewed_count": reviewed,
                "a_main_duration_sec": round(a_dur, 2),
            }
        )
    tasks.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return tasks


def load_external_pc_map(csv_path_str: str) -> dict[str, dict[str, float]]:
    """
    Parse an optional external manifest.csv and return lookup tables for PC values:
    {"by_rel": {...}, "by_name": {...}, "by_stem": {...}}
    """
    result: dict[str, dict[str, float]] = {
        "by_rel": {},
        "by_name": {},
        "by_stem": {},
    }
    if not csv_path_str:
        return result
    csv_path = Path(csv_path_str)
    if not csv_path.is_file():
        return result

    raw_text: str | None = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            raw_text = csv_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if raw_text is None:
        return result

    lines = raw_text.splitlines()
    if not lines:
        return result

    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        return result

    norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f is not None}

    pc_col = None
    for candidate in ("pc", "pc_score", "p_c"):
        if candidate in norm_fields:
            pc_col = norm_fields[candidate]
            break
    if pc_col is None:
        return result

    name_col = None
    for candidate in (
        "rel_path",
        "filename",
        "file_name",
        "file",
        "path",
        "wav",
        "audio",
        "audio_path",
        "clip",
        "name",
        "文件名",
        "路径",
    ):
        if candidate in norm_fields:
            name_col = norm_fields[candidate]
            break
    if name_col is None:
        # Fallback to first non-PC column
        for orig in reader.fieldnames:
            if orig and orig != pc_col:
                name_col = orig
                break
    if name_col is None:
        return result

    for row in reader:
        raw_name = (row.get(name_col) or "").strip()
        raw_pc = (row.get(pc_col) or "").strip()
        if not raw_name or not raw_pc:
            continue
        try:
            pc_val = float(raw_pc)
        except ValueError:
            continue
        if not math.isfinite(pc_val):
            continue

        rel_norm = re.sub(r"^(?:\./)+", "", raw_name.replace("\\", "/")).lower()
        p = Path(raw_name.replace("\\", "/"))
        base_lower = p.name.lower()
        stem_lower = p.stem.lower()
        result["by_rel"][rel_norm] = pc_val
        result["by_name"][base_lower] = pc_val
        result["by_stem"][stem_lower] = pc_val

    return result


def lookup_pc_value(pc_map: dict[str, dict[str, float]], rel_path: str) -> float | None:
    if not pc_map:
        return None
    rel_norm = rel_path.replace("\\", "/").lstrip("./").lower()
    if rel_norm in pc_map["by_rel"]:
        return pc_map["by_rel"][rel_norm]
    p = Path(rel_norm)
    if p.name in pc_map["by_name"]:
        return pc_map["by_name"][p.name]
    if p.stem in pc_map["by_stem"]:
        return pc_map["by_stem"][p.stem]
    return None


def resolve_safe_clip_path(source_dir: str, rel_path: str) -> Path:
    """Safely resolve a task clip path and ensure it stays inside source_dir."""
    root = Path(source_dir).resolve()
    clean_rel = (rel_path or "").replace("\\", "/").lstrip("/")
    if not clean_rel or ".." in Path(clean_rel).parts:
        raise ValueError("非法的音频相对路径。")
    target = (root / clean_rel).resolve()
    if not target.is_relative_to(root):
        raise ValueError("路径越界，拒绝访问。")
    if target.suffix.lower() != ".wav" or not target.is_file():
        raise FileNotFoundError(f"音频文件不存在: {clean_rel}")
    return target


def validate_anchor_paths(paths: list[str]) -> list[str]:
    """Validate up to 2 local .wav anchor paths."""
    cleaned: list[str] = []
    for raw in paths:
        s = (raw or "").strip().strip('"').strip("'")
        if not s:
            continue
        p = Path(s).expanduser().resolve()
        if not p.is_file() or p.suffix.lower() != ".wav":
            raise ValueError(f"锚点文件必须是存在的 .wav 文件: {s}")
        sp = str(p)
        if sp not in cleaned:
            cleaned.append(sp)
        if len(cleaned) >= 2:
            break
    return cleaned


def list_task_exports(task_id: str) -> list[dict[str, Any]]:
    validate_task_id(task_id)
    ensure_workspace_dirs()
    prefix = f"{task_id}_"
    results: list[dict[str, Any]] = []
    for entry in sorted(EXPORTS_DIR.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        summary_file = entry / "export_summary.json"
        if not summary_file.is_file():
            continue
        try:
            with open(summary_file, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            results.append(summary)
        except Exception:
            continue
    return results[:20]


# ---------------------------------------------------------------------------
# Global Gemini AI Decision Config & Separated Stem Screening Storage
# ---------------------------------------------------------------------------


def _mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def _env_api_key_fallback() -> tuple[str, str]:
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val, env_name
    return "", ""


def load_ai_config(include_secret: bool = False) -> dict[str, Any]:
    ensure_workspace_dirs()
    raw: dict[str, Any] = {}
    if AI_CONFIG_PATH.is_file():
        try:
            with open(AI_CONFIG_PATH, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            raw = {}

    cfg: dict[str, Any] = dict(DEFAULT_AI_CONFIG)
    protocol = str(raw.get("protocol") or cfg["protocol"]).strip()
    valid_protocols = ("gemini_decisions", "gemini_native", "openai_compat")
    cfg["protocol"] = protocol if protocol in valid_protocols else "gemini_decisions"

    base_url = str(raw.get("base_url") or cfg["base_url"]).strip().rstrip("/")
    if not base_url:
        base_url = DEFAULT_AI_CONFIG["base_url"]
    cfg["base_url"] = base_url

    model = str(raw.get("model") or cfg["model"]).strip()
    # Migrate unconfigured legacy default (no key saved yet) cleanly to Gemini Decision 2
    if not str(raw.get("api_key") or "").strip() and cfg["protocol"] == "gemini_native" and model == "gemini-3.8-flash":
        cfg["protocol"] = "gemini_decisions"
        model = "gemini-decision-2"
    cfg["model"] = model or DEFAULT_AI_CONFIG["model"]

    cfg["proxy_url"] = str(raw.get("proxy_url") or "").strip()
    try:
        cfg["timeout_sec"] = max(15, min(300, int(raw.get("timeout_sec") or 90)))
    except (TypeError, ValueError):
        cfg["timeout_sec"] = 90
    try:
        cfg["reverb_reject_threshold"] = round(
            max(0.50, min(0.98, float(raw.get("reverb_reject_threshold", DEFAULT_AI_CONFIG["reverb_reject_threshold"])))),
            2,
        )
    except (TypeError, ValueError):
        cfg["reverb_reject_threshold"] = 0.85

    def _parse_int_limit(key: str, default_val: int, max_val: int) -> int:
        try:
            v = raw.get(key)
            if v is None:
                return default_val
            return max(0, min(max_val, int(v)))
        except (TypeError, ValueError):
            return default_val

    cfg["rpm_limit"] = _parse_int_limit("rpm_limit", DEFAULT_AI_CONFIG["rpm_limit"], 100000)
    cfg["tpm_limit"] = _parse_int_limit("tpm_limit", DEFAULT_AI_CONFIG["tpm_limit"], 50000000)
    cfg["rpd_limit"] = _parse_int_limit("rpd_limit", DEFAULT_AI_CONFIG["rpd_limit"], 10000000)

    saved_key = str(raw.get("api_key") or "").strip()
    env_key, env_src = _env_api_key_fallback()
    effective_key = saved_key or env_key

    out: dict[str, Any] = {
        "protocol": cfg["protocol"],
        "base_url": cfg["base_url"],
        "model": cfg["model"],
        "proxy_url": cfg["proxy_url"],
        "timeout_sec": cfg["timeout_sec"],
        "reverb_reject_threshold": cfg["reverb_reject_threshold"],
        "rpm_limit": cfg["rpm_limit"],
        "tpm_limit": cfg["tpm_limit"],
        "rpd_limit": cfg["rpd_limit"],
        "has_api_key": bool(effective_key),
        "api_key_source": "saved" if saved_key else (f"env:{env_src}" if env_key else "none"),
        "api_key_masked": _mask_secret(effective_key),
    }
    if include_secret:
        out["api_key"] = effective_key
    return out


def save_ai_config(payload: dict[str, Any]) -> dict[str, Any]:
    ensure_workspace_dirs()
    with _GLOBAL_LOCK:
        current = load_ai_config(include_secret=True)

        protocol = str(payload.get("protocol") or current["protocol"]).strip()
        if protocol not in ("gemini_decisions", "gemini_native", "openai_compat"):
            raise ValueError("不支持的接口协议，请选择 gemini_decisions、gemini_native 或 openai_compat。")

        raw_base = payload.get("base_url") if "base_url" in payload else current.get("base_url", "")
        base_url = str(raw_base or "").strip().rstrip("/")
        if not base_url:
            base_url = (
                DEFAULT_AI_CONFIG["base_url"]
                if protocol in ("gemini_decisions", "gemini_native")
                else "https://api.openai.com/v1"
            )
        if not (base_url.startswith("http://") or base_url.startswith("https://")):
            raise ValueError("API 地址必须以 http:// 或 https:// 开头。")

        model = str(payload.get("model") or current["model"]).strip()
        if not model:
            raise ValueError("模型名称不能为空。")

        proxy_url = str(payload.get("proxy_url") if "proxy_url" in payload else current["proxy_url"]).strip()
        try:
            timeout_sec = max(15, min(300, int(payload.get("timeout_sec") or current["timeout_sec"])))
        except (TypeError, ValueError):
            timeout_sec = 90
        try:
            raw_rt = payload.get("reverb_reject_threshold")
            rt_val = float(
                raw_rt
                if raw_rt is not None
                else current.get("reverb_reject_threshold", DEFAULT_AI_CONFIG["reverb_reject_threshold"])
            )
            if not math.isfinite(rt_val):
                raise ValueError("non-finite")
            reverb_reject_threshold = round(max(0.50, min(0.98, rt_val)), 2)
        except (TypeError, ValueError):
            reverb_reject_threshold = 0.85

        def _save_int_limit(key: str, max_val: int) -> int:
            fallback = int(current.get(key, DEFAULT_AI_CONFIG[key]))
            if key not in payload or payload.get(key) is None:
                return fallback
            try:
                return max(0, min(max_val, int(payload[key])))
            except (TypeError, ValueError):
                return fallback

        rpm_limit = _save_int_limit("rpm_limit", 100000)
        tpm_limit = _save_int_limit("tpm_limit", 50000000)
        rpd_limit = _save_int_limit("rpd_limit", 10000000)

        clear_key = bool(payload.get("clear_api_key", False))
        incoming_key = payload.get("api_key")
        if clear_key:
            final_key = ""
        elif incoming_key is not None and str(incoming_key).strip():
            s_key = str(incoming_key).strip()
            # Keep existing key if frontend sent back the masked string
            if "..." in s_key and s_key == _mask_secret(current.get("api_key", "")):
                final_key = current.get("api_key", "")
            else:
                final_key = s_key
        else:
            # Read raw saved file so we don't accidentally persist env var unless needed
            raw_saved = ""
            if AI_CONFIG_PATH.is_file():
                try:
                    with open(AI_CONFIG_PATH, "r", encoding="utf-8") as fh:
                        raw_saved = str(json.load(fh).get("api_key") or "").strip()
                except Exception:
                    raw_saved = ""
            final_key = raw_saved

        to_write = {
            "protocol": protocol,
            "base_url": base_url,
            "api_key": final_key,
            "model": model,
            "proxy_url": proxy_url,
            "timeout_sec": timeout_sec,
            "reverb_reject_threshold": reverb_reject_threshold,
            "rpm_limit": rpm_limit,
            "tpm_limit": tpm_limit,
            "rpd_limit": rpd_limit,
            "updated_at": now_iso(),
        }
        _atomic_write_json(AI_CONFIG_PATH, to_write)
        if os.name == "posix":
            try:
                os.chmod(AI_CONFIG_PATH, 0o600)
            except OSError:
                pass
        return load_ai_config(include_secret=False)


def _today_key() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _load_usage_store_unlocked() -> dict[str, Any]:
    today = _today_key()
    if AI_USAGE_PATH.is_file():
        try:
            with open(AI_USAGE_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and data.get("date") == today and isinstance(data.get("models"), dict):
                return data
        except Exception:
            pass
    return {"date": today, "models": {}}


def load_ai_daily_usage(model_id: str) -> dict[str, Any]:
    ensure_workspace_dirs()
    mid = (model_id or "default").strip()
    if mid.startswith("models/"):
        mid = mid[len("models/") :]
    with _GLOBAL_LOCK:
        store = _load_usage_store_unlocked()
        entry = store["models"].get(mid) or {}
        return {
            "date": store["date"],
            "model": mid,
            "requests": int(entry.get("requests") or 0),
            "tokens": int(entry.get("tokens") or 0),
        }


def record_ai_daily_usage(model_id: str, requests_delta: int = 1, tokens_delta: int = 0) -> dict[str, Any]:
    ensure_workspace_dirs()
    mid = (model_id or "default").strip()
    if mid.startswith("models/"):
        mid = mid[len("models/") :]
    with _GLOBAL_LOCK:
        store = _load_usage_store_unlocked()
        entry = store["models"].get(mid) or {"requests": 0, "tokens": 0}
        entry["requests"] = max(0, int(entry.get("requests") or 0) + int(requests_delta))
        entry["tokens"] = max(0, int(entry.get("tokens") or 0) + max(0, int(tokens_delta)))
        entry["updated_at"] = now_iso()
        store["models"][mid] = entry
        _atomic_write_json(AI_USAGE_PATH, store)
        return {
            "date": store["date"],
            "model": mid,
            "requests": entry["requests"],
            "tokens": entry["tokens"],
        }


def reset_ai_daily_usage(model_id: str | None = None) -> dict[str, Any]:
    ensure_workspace_dirs()
    with _GLOBAL_LOCK:
        store = _load_usage_store_unlocked()
        if model_id:
            mid = model_id.strip()
            if mid.startswith("models/"):
                mid = mid[len("models/") :]
            store["models"].pop(mid, None)
        else:
            store["models"] = {}
        _atomic_write_json(AI_USAGE_PATH, store)
        return {"date": store["date"], "models": store["models"]}


def normalize_ui_prefs(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    theme = str(src.get("theme") or DEFAULT_UI_PREFS["theme"]).strip().lower()
    if theme not in ("dark", "light", "warm", "oled"):
        theme = "dark"
    bg_path = str(src.get("bg_image_path") or "").strip().strip('"').strip("'")
    try:
        bg_overlay = max(20, min(92, int(src.get("bg_overlay", DEFAULT_UI_PREFS["bg_overlay"]))))
    except (TypeError, ValueError):
        bg_overlay = DEFAULT_UI_PREFS["bg_overlay"]
    try:
        card_opacity = max(55, min(98, int(src.get("card_opacity", DEFAULT_UI_PREFS["card_opacity"]))))
    except (TypeError, ValueError):
        card_opacity = DEFAULT_UI_PREFS["card_opacity"]
    try:
        glass_blur = max(0, min(24, int(src.get("glass_blur", DEFAULT_UI_PREFS["glass_blur"]))))
    except (TypeError, ValueError):
        glass_blur = DEFAULT_UI_PREFS["glass_blur"]
    bg_fit = str(src.get("bg_fit") or DEFAULT_UI_PREFS["bg_fit"]).strip().lower()
    if bg_fit not in ("cover", "contain"):
        bg_fit = "cover"
    return {
        "theme": theme,
        "bg_image_path": bg_path,
        "bg_overlay": bg_overlay,
        "card_opacity": card_opacity,
        "glass_blur": glass_blur,
        "bg_fit": bg_fit,
    }


def validate_wallpaper_path(raw_path: str) -> Path:
    s = (raw_path or "").strip().strip('"').strip("'")
    if not s:
        raise ValueError("背景图片路径为空。")
    p = Path(s).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"背景图片文件不存在: {p}")
    if p.suffix.lower() not in IMAGE_WALLPAPER_EXTS:
        raise ValueError(f"仅支持常见图片格式 ({', '.join(IMAGE_WALLPAPER_EXTS)})。")
    return p


def load_ui_prefs() -> dict[str, Any]:
    ensure_workspace_dirs()
    raw: dict[str, Any] = {}
    if UI_PREFS_PATH.is_file():
        try:
            with open(UI_PREFS_PATH, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            raw = {}
    prefs = normalize_ui_prefs(raw)
    bg_exists = False
    if prefs["bg_image_path"]:
        try:
            validate_wallpaper_path(prefs["bg_image_path"])
            bg_exists = True
        except Exception:
            bg_exists = False
    prefs["bg_exists"] = bg_exists
    return prefs


def save_ui_prefs(payload: dict[str, Any]) -> dict[str, Any]:
    ensure_workspace_dirs()
    with _GLOBAL_LOCK:
        current = load_ui_prefs()
        merged = dict(current)
        for k in ("theme", "bg_image_path", "bg_overlay", "card_opacity", "glass_blur", "bg_fit"):
            if k in payload and payload[k] is not None:
                merged[k] = payload[k]
        prefs = normalize_ui_prefs(merged)
        if prefs["bg_image_path"]:
            resolved = validate_wallpaper_path(prefs["bg_image_path"])
            prefs["bg_image_path"] = str(resolved)
        to_write = dict(prefs)
        to_write["updated_at"] = now_iso()
        _atomic_write_json(UI_PREFS_PATH, to_write)
        return load_ui_prefs()


def stem_session_path(session_id: str) -> Path:
    validate_task_id(session_id)
    return STEM_SESSIONS_DIR / f"{session_id}.json"


def stem_session_lock(session_id: str) -> threading.RLock:
    return get_task_lock(f"stem_{session_id}")


def _stem_session_lock(session_id: str) -> threading.RLock:
    return stem_session_lock(session_id)


def load_stem_session(session_id: str) -> dict[str, Any]:
    spath = stem_session_path(session_id)
    if not spath.is_file():
        raise FileNotFoundError(f"干音验毒会话不存在: {session_id}")
    with _stem_session_lock(session_id):
        try:
            with open(spath, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"干音验毒会话文件损坏: {session_id}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"干音验毒会话格式非法: {session_id}")
    if not isinstance(data.get("items"), dict):
        data["items"] = {}
    data.setdefault("name", session_id)
    data.setdefault("source_dir", "")
    return data


def save_stem_session(session_id: str, data: dict[str, Any]) -> dict[str, Any]:
    ensure_workspace_dirs()
    spath = stem_session_path(session_id)
    with _stem_session_lock(session_id):
        data["updated_at"] = now_iso()
        _atomic_write_json(spath, data)
    return data


def create_stem_session(source_dir: str, name: str = "") -> dict[str, Any]:
    ensure_workspace_dirs()
    src_str = (source_dir or "").strip().strip('"').strip("'")
    if not src_str:
        raise ValueError("干音目录路径不能为空。")
    src_path = Path(src_str).expanduser().resolve()
    if not src_path.is_dir():
        raise ValueError(f"干音目录不存在: {src_path}")

    clean_name = (name or "").strip() or src_path.name or "干音验毒批次"

    with _GLOBAL_LOCK:
        # Reuse existing session for identical resolved source_dir if one already exists
        for entry in sorted(STEM_SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with open(entry, "r", encoding="utf-8") as fh:
                    existing = json.load(fh)
                if isinstance(existing, dict) and str(existing.get("source_dir") or "") == str(src_path):
                    return existing
            except Exception:
                continue

        sid = sanitize_task_id("", fallback_name=f"stem_{clean_name}")
        base_sid = sid
        idx = 2
        while stem_session_path(sid).exists():
            sid = f"{base_sid[:58]}_{idx}"
            idx += 1

        now = now_iso()
        session = {
            "version": 1,
            "session_id": sid,
            "name": clean_name,
            "source_dir": str(src_path),
            "created_at": now,
            "updated_at": now,
            "items": {},
        }
        save_stem_session(sid, session)
        return session


def list_stem_sessions() -> list[dict[str, Any]]:
    ensure_workspace_dirs()
    sessions: list[dict[str, Any]] = []
    for entry in STEM_SESSIONS_DIR.glob("*.json"):
        if entry.name.endswith(".tmp"):
            continue
        try:
            with open(entry, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            items = data.get("items", {})
            ai_done = sum(1 for it in items.values() if it.get("ai_verdict"))
            dirty = sum(
                1
                for it in items.values()
                if (it.get("manual_decision") or it.get("ai_verdict", {}).get("recommendation")) == "reject_dirty"
            )
            sessions.append(
                {
                    "session_id": data.get("session_id", entry.stem),
                    "name": data.get("name", entry.stem),
                    "source_dir": data.get("source_dir", ""),
                    "updated_at": data.get("updated_at", ""),
                    "total_count": len(items),
                    "ai_done_count": ai_done,
                    "dirty_count": dirty,
                }
            )
        except Exception:
            continue
    sessions.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return sessions


def delete_stem_session(session_id: str) -> None:
    spath = stem_session_path(session_id)
    if not spath.is_file():
        raise FileNotFoundError(f"干音验毒会话不存在: {session_id}")
    with _stem_session_lock(session_id):
        spath.unlink()


def resolve_safe_stem_path(source_dir: str, rel_path: str) -> Path:
    """Safely resolve a separated stem file path and ensure it stays inside source_dir."""
    root = Path(source_dir).resolve()
    clean_rel = (rel_path or "").replace("\\", "/").lstrip("/")
    if not clean_rel or ".." in Path(clean_rel).parts:
        raise ValueError("非法的干音相对路径。")
    target = (root / clean_rel).resolve()
    if not target.is_relative_to(root):
        raise ValueError("路径越界，拒绝访问。")
    if target.suffix.lower() not in AUDIO_STEM_EXTS or not target.is_file():
        raise FileNotFoundError(f"干音文件不存在: {clean_rel}")
    return target


# ---------------------------------------------------------------------------
# Pluggable Local External Acoustic Model Scorer Config (Brouhaha / DNSMOS / Custom)
# ---------------------------------------------------------------------------


def load_external_scorer_config() -> dict[str, Any]:
    ensure_workspace_dirs()
    raw: dict[str, Any] = {}
    if EXTERNAL_SCORER_CONFIG_PATH.is_file():
        try:
            with open(EXTERNAL_SCORER_CONFIG_PATH, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            raw = {}

    cfg = dict(DEFAULT_EXTERNAL_SCORER_CONFIG)
    mode = str(raw.get("mode") or cfg["mode"]).strip()
    if mode in ("disabled", "cli_script", "http_json"):
        cfg["mode"] = mode
    if raw.get("name"):
        cfg["name"] = str(raw["name"]).strip()[:80]
    if "command" in raw and raw["command"] is not None:
        cfg["command"] = str(raw["command"]).strip()
    if "endpoint_url" in raw and raw["endpoint_url"] is not None:
        cfg["endpoint_url"] = str(raw["endpoint_url"]).strip()
    if "extra_args" in raw and raw["extra_args"] is not None:
        cfg["extra_args"] = str(raw["extra_args"]).strip()
    try:
        cfg["timeout_sec"] = max(10, min(600, int(raw.get("timeout_sec", cfg["timeout_sec"]))))
    except (TypeError, ValueError):
        cfg["timeout_sec"] = DEFAULT_EXTERNAL_SCORER_CONFIG["timeout_sec"]
    try:
        cfg["batch_size"] = max(1, min(512, int(raw.get("batch_size", cfg["batch_size"]))))
    except (TypeError, ValueError):
        cfg["batch_size"] = DEFAULT_EXTERNAL_SCORER_CONFIG["batch_size"]
    return cfg


def save_external_scorer_config(payload: dict[str, Any]) -> dict[str, Any]:
    ensure_workspace_dirs()
    with _GLOBAL_LOCK:
        cur = load_external_scorer_config()
        mode = str(payload.get("mode") if "mode" in payload else cur["mode"]).strip()
        if mode not in ("disabled", "cli_script", "http_json"):
            raise ValueError("外部打分插件模式仅支持 disabled / cli_script / http_json。")
        name = str(payload.get("name") if "name" in payload else cur["name"]).strip()[:80] or "本地自定义声学模型"
        command = str(payload.get("command") if "command" in payload else cur["command"]).strip()
        endpoint_url = str(payload.get("endpoint_url") if "endpoint_url" in payload else cur["endpoint_url"]).strip()
        extra_args = str(payload.get("extra_args") if "extra_args" in payload else cur["extra_args"]).strip()

        if mode == "http_json" and not (endpoint_url.startswith("http://") or endpoint_url.startswith("https://")):
            raise ValueError("HTTP 打分接口地址必须以 http:// 或 https:// 开头。")
        if mode == "cli_script" and not command:
            raise ValueError("CLI 脚本模式必须填写可执行命令（如 python scorers/example_scorer.py）。")

        try:
            timeout_sec = max(10, min(600, int(payload.get("timeout_sec", cur["timeout_sec"]))))
        except (TypeError, ValueError):
            timeout_sec = cur["timeout_sec"]
        try:
            batch_size = max(1, min(512, int(payload.get("batch_size", cur["batch_size"]))))
        except (TypeError, ValueError):
            batch_size = cur["batch_size"]

        to_write = {
            "mode": mode,
            "name": name,
            "command": command,
            "endpoint_url": endpoint_url,
            "timeout_sec": timeout_sec,
            "batch_size": batch_size,
            "extra_args": extra_args,
            "updated_at": now_iso(),
        }
        _atomic_write_json(EXTERNAL_SCORER_CONFIG_PATH, to_write)
        return load_external_scorer_config()
