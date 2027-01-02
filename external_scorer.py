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
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from storage import BASE_DIR, RESOURCE_DIR, is_frozen, now_iso


def _normalize_clip_score(raw: dict[str, Any], default_model: str) -> dict[str, Any]:
    """Normalize an external scorer's per-clip dictionary into a stable manifest schema."""
    out: dict[str, Any] = {
        "model": str(raw.get("model") or default_model or "external").strip()[:64],
        "scored_at": now_iso(),
    }
    for k in ("c50_db", "reverb_prob", "mos", "snr_db", "bad_score"):
        v = raw.get(k)
        if v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
            if math.isfinite(fv):
                if k in ("reverb_prob", "bad_score"):
                    fv = max(0.0, min(1.0, fv))
                out[k] = round(fv, 3)
        except (TypeError, ValueError):
            continue
    if raw.get("label"):
        out["label"] = str(raw["label"]).strip()[:32]
    if raw.get("note"):
        out["note"] = str(raw["note"]).strip()[:180]
    return out


def _find_external_python() -> str | None:
    candidates = ("python", "py", "python3") if os.name == "nt" else ("python3", "python")
    for name in candidates:
        found = shutil.which(name)
        if not found:
            continue
        if os.name == "nt" and "windowsapps" in found.lower():
            continue
        return found
    return None


def _is_builtin_example_scorer(cleaned: list[str]) -> bool:
    if len(cleaned) < 2:
        return False
    target = cleaned[1].replace("\\", "/").lstrip("./")
    return target == "scorers/example_scorer.py"


def _resolve_cli_argv(command: str) -> list[str]:
    parts = shlex.split(command, posix=False)
    if not parts:
        raise ValueError("CLI 命令不能为空。")
    # Strip surrounding quotes preserved by posix=False on Windows
    cleaned = [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in ('"', "'") else p for p in parts]
    # Map bare `python` / `python3` to the exact active interpreter for reliability
    if cleaned[0].lower() in ("python", "python3", "py"):
        if is_frozen():
            if _is_builtin_example_scorer(cleaned):
                return [sys.executable, "--run-example-scorer", *cleaned[2:]]
            ext_py = _find_external_python()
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
    for arg in argv[1:]:
        if arg.startswith("-"):
            continue
        cand = Path(arg)
        if not cand.is_absolute() and not (BASE_DIR / cand).exists() and (RESOURCE_DIR / cand).exists():
            return RESOURCE_DIR
        break
    return BASE_DIR


def _clamp_timeout(raw: Any, default: int = 120) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return max(10, min(600, int(raw)))
    except (TypeError, ValueError):
        return default


def _clamp_batch_size(raw: Any, default: int = 48) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return max(1, min(512, int(raw)))
    except (TypeError, ValueError):
        return default


def _kill_proc_tree(proc: subprocess.Popen[bytes]) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _parse_cli_json(stdout_txt: str) -> dict[str, Any]:
    try:
        parsed = json.loads(stdout_txt)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stdout_txt):
        if ch != "{":
            continue
        if idx > 0 and stdout_txt[idx - 1] not in ("\n", "\r", " ", "\t"):
            continue
        try:
            obj, _end = decoder.raw_decode(stdout_txt, idx)
            if isinstance(obj, dict) and ("ok" in obj or "results" in obj):
                return obj
        except json.JSONDecodeError:
            continue
    for idx, ch in enumerate(stdout_txt):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(stdout_txt, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise RuntimeError(f"外部打分脚本输出的 JSON 格式无效: {stdout_txt[:220]}")


def _invoke_cli_batch(
    cfg: dict[str, Any],
    payload: dict[str, Any],
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    argv = _resolve_cli_argv(str(cfg.get("command") or ""))
    timeout_sec = _clamp_timeout(cfg.get("timeout_sec"), 120)
    stdin_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "cwd": str(_resolve_cli_cwd(argv)),
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    proc = subprocess.Popen(argv, **popen_kwargs)
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    def _read_stream(stream: Any, bucket: list[bytes]) -> None:
        if stream is None:
            return
        try:
            bucket.append(stream.read(32 * 1024 * 1024))
        except Exception:
            pass

    t_out = threading.Thread(target=_read_stream, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_read_stream, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    try:
        if proc.stdin is not None:
            proc.stdin.write(stdin_bytes)
            proc.stdin.close()
    except OSError:
        pass

    deadline = time.monotonic() + timeout_sec
    while proc.poll() is None:
        if cancel_check and cancel_check():
            _kill_proc_tree(proc)
            proc.wait(timeout=2)
            raise RuntimeError("外部打分任务已被用户停止。")
        if time.monotonic() >= deadline:
            _kill_proc_tree(proc)
            proc.wait(timeout=2)
            raise RuntimeError(f"外部打分脚本执行超时 (>{timeout_sec}s)。")
        time.sleep(0.1)

    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    stdout_txt = b"".join(out_chunks).decode("utf-8", errors="replace").strip()
    stderr_txt = b"".join(err_chunks).decode("utf-8", errors="replace").strip()

    if proc.returncode != 0:
        detail = stderr_txt[:400] or stdout_txt[:300] or f"退出码 {proc.returncode}"
        raise RuntimeError(f"外部打分脚本执行失败 (exit {proc.returncode}): {detail}")

    if not stdout_txt:
        raise RuntimeError("外部打分脚本未输出任何 JSON 内容。")

    return _parse_cli_json(stdout_txt)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(req.full_url, code, f"安全限制：外部打分 HTTP 接口不允许重定向 ({code} -> {newurl})", headers, fp)


def _invoke_http_batch(
    cfg: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    url = str(cfg.get("endpoint_url") or "").strip()
    parsed_url = urlsplit(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        raise ValueError("HTTP 外部打分接口地址必须以 http:// 或 https:// 开头并包含有效主机名。")
    host_l = parsed_url.hostname.lower()
    allow_remote = bool(cfg.get("allow_remote_http", False))
    if not allow_remote and host_l not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"安全限制：HTTP 外部打分仅允许回环地址 (127.0.0.1 / localhost / ::1)，当前为 {host_l}。")

    timeout_sec = _clamp_timeout(cfg.get("timeout_sec"), 120)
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
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            raw_bytes = resp.read(32 * 1024 * 1024 + 1)
            if len(raw_bytes) > 32 * 1024 * 1024:
                raise RuntimeError("外部打分 HTTP 接口响应体超过 32MB 限制。")
            raw = raw_bytes.decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"外部打分 HTTP 接口返回 {resp.status}: {raw[:300]}")
    except urllib.error.HTTPError as exc:
        err_body = exc.read(8192).decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"外部打分 HTTP 错误 {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本地外部打分服务 ({url}): {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"外部打分 HTTP 接口超时 (>{timeout_sec}s): {url}") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"外部打分 HTTP 接口返回非 JSON 响应: {raw[:220]}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("外部打分 HTTP 接口未返回 JSON 对象。")
    return parsed


def _invoke_batch(
    cfg: dict[str, Any],
    payload: dict[str, Any],
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    mode = str(cfg.get("mode") or "disabled")
    if mode == "cli_script":
        return _invoke_cli_batch(cfg, payload, cancel_check=cancel_check)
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
    if resp.get("ok") is False:
        raise RuntimeError(str(resp.get("message") or "外部打分插件返回失败 (ok=false)"))
    latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
    model_name = str(resp.get("model") or cfg.get("name") or "external")
    results = resp.get("results") if isinstance(resp.get("results"), dict) else {}
    sample_res = None
    if sample_clip and sample_clip["rel_path"] in results and isinstance(results[sample_clip["rel_path"]], dict):
        entry = results[sample_clip["rel_path"]]
        if entry.get("label") == "error":
            raise RuntimeError(str(entry.get("note") or "示例音频打分失败"))
        sample_res = _normalize_clip_score(entry, model_name)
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
    batch_size = _clamp_batch_size(cfg.get("batch_size"), 48)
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
        resp = _invoke_batch(cfg, payload, cancel_check=cancel_check)
        if resp.get("ok") is False:
            raise RuntimeError(str(resp.get("message") or "外部打分插件返回失败 (ok=false)"))
        model_name = str(resp.get("model") or default_name)
        raw_results = resp.get("results") if isinstance(resp.get("results"), dict) else {}
        batch_norm: dict[str, dict[str, Any]] = {}
        for item in chunk:
            rp = item["rel_path"]
            entry = raw_results.get(rp)
            if isinstance(entry, dict) and entry.get("label") != "error":
                norm = _normalize_clip_score(entry, model_name)
                batch_norm[rp] = norm
                all_scores[rp] = norm
            else:
                failed += 1
        done += len(chunk)
        if on_batch_done:
            on_batch_done(batch_norm, done, total)

    return all_scores, failed
