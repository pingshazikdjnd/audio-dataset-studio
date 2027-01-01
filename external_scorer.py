"""
Pluggable Local External Acoustic Model Scorer Interface for Audio Dataset Studio.

Zero new dependencies (pure Python 3.11 standard library).
Allows plugging in dedicated local audio QC models — such as Brouhaha (C50 clarity),
DNSMOS (SIG/BAK/OVRL), NISQA, or custom PyTorch/ONNX scripts — without coupling them
into the core studio runtime.

Two supported protocols:
  1) cli_script:
     Spawns configured command (e.g. `python scorers/example_scorer.py`), sends UTF-8 JSON
     on stdin:
       {"task_id": "...", "ping": false, "extra_args": "", "clips": [{"rel_path": "...", "abs_path": "..."}]}
     Reads UTF-8 JSON from stdout:
       {"ok": true, "model": "brouhaha-c50", "results": {"0_1_0.wav": {"c50_db": 18.2, "reverb_prob": 0.12, "mos": 3.9, "bad_score": 0.15, "label": "clean", "note": "..."}}}
  2) http_json:
     POSTs the exact same JSON payload to a local HTTP service (e.g. http://127.0.0.1:8123/score),
     ideal for persistent GPU/CPU model servers that keep weights warm in memory.
"""

from __future__ import annotations

import json
import math
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from storage import BASE_DIR, RESOURCE_DIR, is_frozen, now_iso


def _normalize_clip_score(raw: dict[str, Any], default_model: str) -> dict[str, Any]:
    """Normalize an external scorer's per-clip dictionary into a stable manifest schema."""
    out: dict[str, Any] = {
        "model": str(raw.get("model") or default_model or "external").strip()[:64],
        "scored_at": now_iso(),
    }
    for k in ("c50_db", "reverb_prob", "mos", "snr_db", "bad_score"):
        v = raw.get(k)
        if v is None:
            continue
        try:
            fv = float(v)
            if math.isfinite(fv):
                out[k] = round(fv, 3)
        except (TypeError, ValueError):
            continue
    if raw.get("label"):
        out["label"] = str(raw["label"]).strip()[:32]
    if raw.get("note"):
        out["note"] = str(raw["note"]).strip()[:180]
    return out


def _resolve_cli_argv(command: str) -> list[str]:
    parts = shlex.split(command, posix=False)
    if not parts:
        raise ValueError("CLI 命令不能为空。")
    # Strip surrounding quotes preserved by posix=False on Windows
    cleaned = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in ('"', "'") else p for p in parts]
    # Map bare `python` / `python3` to the exact active interpreter for reliability
    if cleaned[0].lower() in ("python", "python3", "py"):
        if is_frozen():
            ext_py = shutil.which("python3") or shutil.which("python") or shutil.which("py")
            if not ext_py:
                raise RuntimeError(
                    "当前为独立打包版，未在系统 PATH 中检测到 Python 解释器。"
                    "请在命令中填写外部 Python 完整路径（如 python.exe），或改用 HTTP 服务模式。"
                )
            cleaned[0] = ext_py
        else:
            cleaned[0] = sys.executable
    return cleaned


def _resolve_cli_cwd(argv: list[str]) -> Path:
    if len(argv) >= 2:
        cand = Path(argv[1])
        if not cand.is_absolute() and not (BASE_DIR / cand).exists() and (RESOURCE_DIR / cand).exists():
            return RESOURCE_DIR
    return BASE_DIR


def _invoke_cli_batch(
    cfg: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    argv = _resolve_cli_argv(str(cfg.get("command") or ""))
    timeout_sec = int(cfg.get("timeout_sec") or 120)
    stdin_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    proc = subprocess.run(
        argv,
        input=stdin_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(_resolve_cli_cwd(argv)),
        timeout=timeout_sec,
        check=False,
    )
    stdout_txt = proc.stdout.decode("utf-8", errors="replace").strip()
    stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()

    if proc.returncode != 0:
        detail = stderr_txt[:400] or stdout_txt[:300] or f"退出码 {proc.returncode}"
        raise RuntimeError(f"外部打分脚本执行失败 (exit {proc.returncode}): {detail}")

    if not stdout_txt:
        raise RuntimeError("外部打分脚本未输出任何 JSON 内容。")

    # Allow scripts that emit log lines before the final JSON line
    parsed: Any = None
    try:
        parsed = json.loads(stdout_txt)
    except json.JSONDecodeError:
        for line in reversed(stdout_txt.splitlines()):
            line_s = line.strip()
            if line_s.startswith("{") and line_s.endswith("}"):
                try:
                    parsed = json.loads(line_s)
                    break
                except json.JSONDecodeError:
                    continue
    if not isinstance(parsed, dict):
        raise RuntimeError(f"外部打分脚本输出的 JSON 格式无效: {stdout_txt[:220]}")
    return parsed


def _invoke_http_batch(
    cfg: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    url = str(cfg.get("endpoint_url") or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("HTTP 外部打分接口地址必须以 http:// 或 https:// 开头。")
    timeout_sec = int(cfg.get("timeout_sec") or 120)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "Audio-Dataset-Studio/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"外部打分 HTTP 接口返回 {resp.status}: {raw[:300]}")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"外部打分 HTTP 错误 {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本地外部打分服务 ({url}): {exc.reason}") from exc

    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError("外部打分 HTTP 接口未返回 JSON 对象。")
    return parsed


def _invoke_batch(cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    mode = str(cfg.get("mode") or "disabled")
    if mode == "cli_script":
        return _invoke_cli_batch(cfg, payload)
    if mode == "http_json":
        return _invoke_http_batch(cfg, payload)
    raise ValueError("外部声学打分插件尚未启用（请先在「设置 → 外部打分插件」选择 CLI 或 HTTP 模式）。")


def test_external_scorer(
    cfg: dict[str, Any],
    sample_clip: dict[str, str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    payload: dict[str, Any] = {
        "task_id": "__ping__",
        "ping": sample_clip is None,
        "extra_args": str(cfg.get("extra_args") or ""),
        "clips": [sample_clip] if sample_clip else [],
    }
    resp = _invoke_batch(cfg, payload)
    latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
    model_name = str(resp.get("model") or cfg.get("name") or "external")
    results = resp.get("results") if isinstance(resp.get("results"), dict) else {}
    sample_res = None
    if sample_clip and sample_clip["rel_path"] in results and isinstance(results[sample_clip["rel_path"]], dict):
        sample_res = _normalize_clip_score(results[sample_clip["rel_path"]], model_name)
    return {
        "ok": True,
        "mode": cfg.get("mode"),
        "model": model_name,
        "latency_ms": latency_ms,
        "message": str(resp.get("message") or "接口连通正常"),
        "sample_result": sample_res,
    }


def score_clips_external(
    cfg: dict[str, Any],
    task_id: str,
    clips: list[dict[str, str]],
    on_batch_done: Callable[[dict[str, dict[str, Any]], int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, dict[str, Any]], int]:
    """
    Run external scorer in chunks and invoke `on_batch_done(batch_scores, done_count, total)`
    after each batch so callers can checkpoint into manifest.json cleanly.
    Returns (all_scores, failed_count).
    """
    batch_size = max(1, min(512, int(cfg.get("batch_size") or 48)))
    total = len(clips)
    all_scores: dict[str, dict[str, Any]] = {}
    failed = 0
    done = 0
    default_name = str(cfg.get("name") or "external")

    for start in range(0, total, batch_size):
        if cancel_check and cancel_check():
            break
        chunk = clips[start : start + batch_size]
        payload = {
            "task_id": task_id,
            "ping": False,
            "extra_args": str(cfg.get("extra_args") or ""),
            "clips": chunk,
        }
        resp = _invoke_batch(cfg, payload)
        model_name = str(resp.get("model") or default_name)
        raw_results = resp.get("results") if isinstance(resp.get("results"), dict) else {}
        batch_norm: dict[str, dict[str, Any]] = {}
        for item in chunk:
            rp = item["rel_path"]
            entry = raw_results.get(rp)
            if isinstance(entry, dict):
                norm = _normalize_clip_score(entry, model_name)
                batch_norm[rp] = norm
                all_scores[rp] = norm
            else:
                failed += 1
        done += len(chunk)
        if on_batch_done:
            on_batch_done(batch_norm, done, total)

    return all_scores, failed
