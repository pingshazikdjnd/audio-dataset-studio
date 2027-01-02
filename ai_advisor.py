"""
Zero-new-dependency Gemini multimodal decision advisor for Audio Dataset Studio.

Uses ONLY Python 3.11 standard library for HTTP/HTTPS/SOCKS5 networking + audio
encoding alongside existing numpy/scipy/soundfile:
  - Supports Google native Gemini REST API (generativelanguage.googleapis.com or relays)
    with both inlineData and Gemini Files API resumable uploads.
  - Supports OpenAI-compatible multimodal chat/completions relays (input_audio).
  - Supports HTTP/HTTPS proxy AND pure-stdlib SOCKS5 / SOCKS5h proxy (no PySocks/socksio).
  - 100% advisory: never moves, modifies, or deletes source WAV files, and never
    overwrites human_label automatically.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import logging
import math
import re
import socket
import ssl
import struct
import threading
import time
import urllib.parse
import wave
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy import signal

from audio_analyzer import _compute_frame_rms_db, hz_to_note_name
from storage import load_ai_daily_usage, now_iso, record_ai_daily_usage

_STEM_MIME_MAP = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mp3",
}


class QuotaLimitReachedError(RuntimeError):
    """Raised when the configured daily RPD ceiling is reached."""


class CancelledByUserError(RuntimeError):
    """Raised when a batch worker cancels while waiting on rate-limit pacing."""


class _DecisionsRateLimiter:
    """
    Thread-safe per-model sliding-window pacer calibrated to Google AI Studio
    Free Tier limits (default 200 RPM / 50,000 TPM / 10,000 RPD).

    - Applies a 92% safety factor (e.g. 184 RPM / 46,000 TPM) to absorb clock skew.
    - Reserves estimated tokens pre-flight and reconciles with exact Google
      `usage.total_input_tokens` post-flight.
    - Propagates 429 cooldown across all worker threads so bursts never stampede.
    """

    WINDOW_SEC = 60.5
    SAFETY_FACTOR = 0.92

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[str, list[dict[str, Any]]] = {}
        self._cooldown_until: dict[str, float] = {}
        self._waiting_count: dict[str, int] = {}
        self._in_flight: dict[str, int] = {}
        self._seq = 0

    def _prune_unlocked(self, mid: str, now: float) -> list[dict[str, Any]]:
        cutoff = now - self.WINDOW_SEC
        win = self._windows.get(mid)
        if not win:
            self._windows[mid] = []
            return self._windows[mid]
        pruned = [e for e in win if e["ts"] > cutoff]
        self._windows[mid] = pruned
        return pruned

    def _sleep_cooperative(self, duration: float, cancel_check: Callable[[], bool] | None) -> None:
        deadline = time.monotonic() + max(0.05, duration)
        while True:
            if cancel_check and cancel_check():
                raise CancelledByUserError("用户已请求停止")
            rem = deadline - time.monotonic()
            if rem <= 0:
                return
            time.sleep(min(0.25, rem))

    def acquire(
        self,
        model: str,
        est_tokens: int,
        rpm_limit: int = 200,
        tpm_limit: int = 50000,
        rpd_limit: int = 10000,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int:
        mid = _normalize_model_id(model) or "default"
        rpm = max(0, int(rpm_limit or 0))
        tpm = max(0, int(tpm_limit or 0))
        rpd = max(0, int(rpd_limit or 0))
        eff_rpm = max(1, int(rpm * self.SAFETY_FACTOR)) if rpm > 0 else 0
        eff_tpm = max(1000, int(tpm * self.SAFETY_FACTOR)) if tpm > 0 else 0
        est_tok = max(1, int(est_tokens))

        while True:
            if cancel_check and cancel_check():
                raise CancelledByUserError("用户已请求停止")

            wait_sec = 0.0
            with self._lock:
                if rpd > 0:
                    daily = load_ai_daily_usage(mid)
                    in_flight_n = int(self._in_flight.get(mid, 0))
                    if int(daily["requests"]) + in_flight_n >= rpd:
                        raise QuotaLimitReachedError(
                            f"模型「{mid}」今日已达免费层 RPD 上限（{daily['requests']} / {rpd} 次），已自动停止以保护额度。"
                        )

                now = time.monotonic()
                win = self._prune_unlocked(mid, now)
                cd = float(self._cooldown_until.get(mid, 0.0))
                if cd > now:
                    wait_sec = max(wait_sec, cd - now)

                used_reqs = len(win)
                used_toks = sum(int(e["tokens"]) for e in win)

                if wait_sec <= 0.0 and eff_rpm > 0 and used_reqs + 1 > eff_rpm and win:
                    wait_sec = max(wait_sec, (win[0]["ts"] + self.WINDOW_SEC) - now + 0.05)

                if wait_sec <= 0.0 and eff_tpm > 0 and used_reqs > 0 and (used_toks + est_tok > eff_tpm):
                    needed = (used_toks + est_tok) - eff_tpm
                    freed = 0
                    for entry in win:
                        freed += int(entry["tokens"])
                        if freed >= needed:
                            wait_sec = max(wait_sec, (entry["ts"] + self.WINDOW_SEC) - now + 0.05)
                            break
                    if wait_sec <= 0.0:
                        wait_sec = max(0.5, (win[0]["ts"] + self.WINDOW_SEC) - now + 0.05)

                if wait_sec <= 0.0:
                    self._seq += 1
                    rid = self._seq
                    win.append({"id": rid, "ts": now, "tokens": est_tok})
                    self._in_flight[mid] = self._in_flight.get(mid, 0) + 1
                    return rid

                self._waiting_count[mid] = self._waiting_count.get(mid, 0) + 1

            try:
                self._sleep_cooperative(wait_sec, cancel_check)
            finally:
                with self._lock:
                    self._waiting_count[mid] = max(0, self._waiting_count.get(mid, 0) - 1)

    def reconcile(self, model: str, rid: int, actual_tokens: int) -> None:
        mid = _normalize_model_id(model) or "default"
        tok = max(0, int(actual_tokens))
        with self._lock:
            self._in_flight[mid] = max(0, self._in_flight.get(mid, 0) - 1)
            for e in self._windows.get(mid, []):
                if e["id"] == rid:
                    if tok > 0:
                        e["tokens"] = tok
                    break
        record_ai_daily_usage(mid, requests_delta=1, tokens_delta=tok)

    def release(self, model: str, rid: int, is_429: bool = False, retry_after_sec: float = 0.0) -> None:
        mid = _normalize_model_id(model) or "default"
        with self._lock:
            self._in_flight[mid] = max(0, self._in_flight.get(mid, 0) - 1)
            now = time.monotonic()
            win = self._windows.get(mid)
            if win is not None and not is_429:
                self._windows[mid] = [e for e in win if e["id"] != rid]
            if is_429:
                backoff = max(8.0, float(retry_after_sec or 15.0))
                self._cooldown_until[mid] = max(float(self._cooldown_until.get(mid, 0.0)), now + backoff)

    def get_snapshot(
        self,
        model: str,
        rpm_limit: int = 200,
        tpm_limit: int = 50000,
        rpd_limit: int = 10000,
    ) -> dict[str, Any]:
        mid = _normalize_model_id(model) or "default"
        daily = load_ai_daily_usage(mid)
        with self._lock:
            now = time.monotonic()
            win = self._prune_unlocked(mid, now)
            rpm_used = len(win)
            tpm_used = sum(int(e["tokens"]) for e in win)
            cd_rem = max(0.0, round(float(self._cooldown_until.get(mid, 0.0)) - now, 1))
            waiting = int(self._waiting_count.get(mid, 0))
        rpd = max(0, int(rpd_limit or 0))
        rpd_used = int(daily["requests"])
        return {
            "model": mid,
            "date": daily["date"],
            "rpm_used": rpm_used,
            "rpm_limit": max(0, int(rpm_limit or 0)),
            "tpm_used": tpm_used,
            "tpm_limit": max(0, int(tpm_limit or 0)),
            "rpd_used": rpd_used,
            "rpd_limit": rpd,
            "rpd_remaining": max(0, rpd - rpd_used) if rpd > 0 else None,
            "tokens_today": int(daily["tokens"]),
            "throttled": waiting > 0 or cd_rem > 0.0,
            "cooldown_sec": cd_rem,
        }


RATE_LIMITER = _DecisionsRateLimiter()


def get_ai_quota_snapshot(cfg: dict[str, Any]) -> dict[str, Any]:
    return RATE_LIMITER.get_snapshot(
        model=str(cfg.get("model") or "gemini-decision-2"),
        rpm_limit=int(cfg.get("rpm_limit", 200) or 0),
        tpm_limit=int(cfg.get("tpm_limit", 50000) or 0),
        rpd_limit=int(cfg.get("rpd_limit", 10000) or 0),
    )


def _parse_retry_after_sec(resp_headers: dict[str, str], default_sec: float) -> float:
    ra = (resp_headers or {}).get("retry-after", "").strip()
    if ra:
        try:
            v = float(ra)
            if 1.0 <= v <= 120.0:
                return v
        except ValueError:
            try:
                dt = parsedate_to_datetime(ra)
                diff = dt.timestamp() - time.time()
                if 1.0 <= diff <= 120.0:
                    return diff
            except Exception:
                pass
    return default_sec


def _estimate_request_tokens(text_chars: int, audio_duration_sec: float = 0.0, is_decisions: bool = True) -> int:
    # Empirical Gemini Decision 2 measurement: ~30.3 audio tok/s (use 33 tok/s safe bound)
    # plus ~160 fixed schema overhead + ~text_chars / 3.8
    text_tok = (160 if is_decisions else 80) + int(max(0, text_chars) / 3.8)
    audio_tok = int(math.ceil(max(0.0, float(audio_duration_sec)) * 33.0))
    return max(64, text_tok + audio_tok)


# ---------------------------------------------------------------------------
# Pure Python 3.11 Stdlib Proxy Transport (Direct / HTTP CONNECT / SOCKS5h)
# ---------------------------------------------------------------------------


def _socks5_connect(
    proxy_host: str,
    proxy_port: int,
    dest_host: str,
    dest_port: int,
    timeout: float,
    remote_dns: bool = True,
    username: str = "",
    password: str = "",
) -> socket.socket:
    sock = socket.create_connection((proxy_host, proxy_port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        methods = [0x00, 0x02] if (username or password) else [0x00]
        sock.sendall(bytes([0x05, len(methods), *methods]))
        resp = sock.recv(2)
        if len(resp) < 2 or resp[0] != 0x05:
            raise ConnectionError("SOCKS5 代理握手失败（非 SOCKS5 服务）。")
        chosen = resp[1]
        if chosen == 0xFF:
            raise ConnectionError("SOCKS5 代理拒绝了认证方式。")
        if chosen == 0x02:
            u_b = username.encode("utf-8")
            p_b = password.encode("utf-8")
            sock.sendall(bytes([0x01, len(u_b)]) + u_b + bytes([len(p_b)]) + p_b)
            auth_resp = sock.recv(2)
            if len(auth_resp) < 2 or auth_resp[1] != 0x00:
                raise ConnectionError("SOCKS5 代理用户名或密码认证失败。")

        if not remote_dns:
            try:
                ip_bytes = socket.inet_aton(dest_host)
                addr_block = bytes([0x01]) + ip_bytes
            except OSError:
                remote_dns = True

        if remote_dns:
            host_b = dest_host.encode("idna")
            if len(host_b) > 255:
                raise ValueError(f"目标主机名过长: {dest_host}")
            addr_block = bytes([0x03, len(host_b)]) + host_b

        req = bytes([0x05, 0x01, 0x00]) + addr_block + struct.pack(">H", dest_port)
        sock.sendall(req)

        head = _recv_exact(sock, 4)
        if head[0] != 0x05 or head[1] != 0x00:
            raise ConnectionError(f"SOCKS5 代理连接目标失败（状态码 {head[1]}）。")
        atyp = head[3]
        if atyp == 0x01:
            _recv_exact(sock, 4 + 2)
        elif atyp == 0x03:
            alen = _recv_exact(sock, 1)[0]
            _recv_exact(sock, alen + 2)
        elif atyp == 0x04:
            _recv_exact(sock, 16 + 2)
        return sock
    except Exception:
        try:
            sock.close()
        except Exception:
            pass
        raise


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("代理连接在握手阶段意外断开。")
        buf.extend(chunk)
    return bytes(buf)


def _sanitize_proxy_url(proxy_url: str) -> str:
    try:
        pu = urllib.parse.urlparse(proxy_url)
        scheme = pu.scheme or "http"
        host = pu.hostname or ""
        port = f":{pu.port}" if pu.port else ""
        return f"{scheme}://{host}{port}" if host else f"{scheme}://***"
    except Exception:
        return "<invalid-proxy>"


def _http_proxy_connect(
    pu: urllib.parse.ParseResult,
    dest_host: str,
    dest_port: int,
    timeout: float,
) -> socket.socket:
    scheme = (pu.scheme or "http").lower()
    p_host = pu.hostname or ""
    p_port = pu.port or (443 if scheme == "https" else 80)
    raw_sock = socket.create_connection((p_host, p_port), timeout=timeout)
    try:
        if scheme == "https":
            raw_sock = ssl.create_default_context().wrap_socket(raw_sock, server_hostname=p_host)
        connect_req = (
            f"CONNECT {dest_host}:{dest_port} HTTP/1.1\r\n"
            f"Host: {dest_host}:{dest_port}\r\n"
        )
        if pu.username or pu.password:
            cred = f"{urllib.parse.unquote(pu.username or '')}:{urllib.parse.unquote(pu.password or '')}"
            token = base64.b64encode(cred.encode("utf-8")).decode("ascii")
            connect_req += f"Proxy-Authorization: Basic {token}\r\n"
        connect_req += "\r\n"
        raw_sock.sendall(connect_req.encode("ascii"))

        buf = bytearray()
        while b"\r\n\r\n" not in buf and len(buf) < 16384:
            chunk = raw_sock.recv(1024)
            if not chunk:
                break
            buf.extend(chunk)
        status_line = buf.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        if not re.match(r"^HTTP/\d(?:\.\d)?\s+200\b", status_line):
            raise ConnectionError(f"HTTP 代理 CONNECT 失败: {status_line}")
        return raw_sock
    except Exception:
        try:
            raw_sock.close()
        except OSError:
            pass
        raise


class _ProxiedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        port: int | None = None,
        proxy_url: str = "",
        timeout: float = 90.0,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._proxy_url = proxy_url.strip()

    def connect(self) -> None:
        if not self._proxy_url:
            super().connect()
            return

        pu = urllib.parse.urlparse(self._proxy_url)
        scheme = (pu.scheme or "http").lower()
        p_host = pu.hostname
        if not p_host:
            raise ValueError(f"代理地址格式错误: {_sanitize_proxy_url(self._proxy_url)}")
        target_port = self.port or 443

        if scheme in ("socks5", "socks5h"):
            p_port = pu.port or 1080
            raw_sock = _socks5_connect(
                proxy_host=p_host,
                proxy_port=p_port,
                dest_host=self.host,
                dest_port=target_port,
                timeout=self.timeout or 60.0,
                remote_dns=(scheme == "socks5h"),
                username=urllib.parse.unquote(pu.username or ""),
                password=urllib.parse.unquote(pu.password or ""),
            )
            try:
                self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
            except Exception:
                try:
                    raw_sock.close()
                except OSError:
                    pass
                raise
        elif scheme in ("http", "https"):
            raw_sock = _http_proxy_connect(pu, self.host, target_port, timeout=float(self.timeout or 60.0))
            try:
                self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
            except Exception:
                try:
                    raw_sock.close()
                except OSError:
                    pass
                raise
        else:
            raise ValueError(f"不支持的代理协议: {scheme}（请使用 http:// 或 socks5h://）")


class _ProxiedHTTPConnection(http.client.HTTPConnection):
    def __init__(
        self,
        host: str,
        port: int | None = None,
        proxy_url: str = "",
        timeout: float = 90.0,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout)
        self._proxy_url = proxy_url.strip()

    def connect(self) -> None:
        if not self._proxy_url:
            super().connect()
            return
        pu = urllib.parse.urlparse(self._proxy_url)
        scheme = (pu.scheme or "http").lower()
        p_host = pu.hostname
        if not p_host:
            raise ValueError(f"代理地址格式错误: {_sanitize_proxy_url(self._proxy_url)}")
        target_port = self.port or 80
        if scheme in ("socks5", "socks5h"):
            self.sock = _socks5_connect(
                proxy_host=p_host,
                proxy_port=pu.port or 1080,
                dest_host=self.host,
                dest_port=target_port,
                timeout=self.timeout or 60.0,
                remote_dns=(scheme == "socks5h"),
                username=urllib.parse.unquote(pu.username or ""),
                password=urllib.parse.unquote(pu.password or ""),
            )
        elif scheme in ("http", "https"):
            self.sock = _http_proxy_connect(pu, self.host, target_port, timeout=float(self.timeout or 60.0))
        else:
            raise ValueError(f"不支持的代理协议: {scheme}（请使用 http:// 或 socks5h://）")


def _http_request(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    proxy_url: str = "",
    timeout_sec: int = 90,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if not host:
        raise ValueError(f"无效 URL: {url}")
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    conn: http.client.HTTPConnection
    if scheme == "https":
        ctx = ssl.create_default_context()
        conn = _ProxiedHTTPSConnection(host, port=port, proxy_url=proxy_url, timeout=float(timeout_sec), context=ctx)
    elif scheme == "http":
        conn = _ProxiedHTTPConnection(host, port=port, proxy_url=proxy_url, timeout=float(timeout_sec))
    else:
        raise ValueError(f"不支持的 URL 协议: {scheme}")

    req_headers = dict(headers or {})
    if not any(k.lower() == "user-agent" for k in req_headers):
        req_headers["User-Agent"] = "Audio-Dataset-Studio/1.0"

    try:
        conn.request(method.upper(), path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw_bytes = resp.read(16 * 1024 * 1024 + 1)
        if len(raw_bytes) > 16 * 1024 * 1024:
            raise RuntimeError("AI 接口响应体超过 16MB 限制。")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw_bytes
    except (socket.timeout, TimeoutError) as exc:
        raise TimeoutError(f"请求超时 ({timeout_sec}s)，请检查网络或代理设置。") from exc
    except OSError as exc:
        hint = "（请检查代理地址是否正确，如 socks5h://127.0.0.1:10808 或中转 Base URL）" if proxy_url else "（国内直连官方 API 需填写中转 Base URL 或本地代理地址）"
        raise ConnectionError(f"网络连接失败: {exc} {hint}") from exc
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _format_api_error(
    status: int,
    raw_bytes: bytes,
    endpoint: str = "",
    protocol: str = "",
) -> str:
    txt = raw_bytes.decode("utf-8", errors="replace").strip()
    detail = txt
    try:
        j = json.loads(txt)
        if isinstance(j, dict):
            err = j.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or txt)
            elif isinstance(err, str):
                detail = err
    except Exception:
        pass
    if len(detail) > 280:
        detail = detail[:280] + "..."
    ep_suffix = f" [请求: {endpoint}]" if endpoint else ""
    if status in (401, 403):
        if protocol == "openai_compat" and "oauth 2" in detail.lower():
            return (
                f"API 鉴权协议不匹配 (HTTP {status}){ep_suffix}："
                "检测到上游是 Google 原生接口/CF Worker 反代（不接受 Bearer 鉴权），"
                "请将「接口协议类型」改为第一项「Google Gemini Decisions API（支持官方直连 & CF Worker 反代）」。"
            )
        return f"API 鉴权失败 (HTTP {status}){ep_suffix}: {detail}"
    if status == 404:
        return f"模型或接口地址不存在 (HTTP 404){ep_suffix}: {detail or '（上游返回空内容，请检查接口协议类型与 Base URL）'}"
    if status == 429:
        return f"触发频率/额度限制 (HTTP 429){ep_suffix}，可调低并发数后重试: {detail}"
    return f"AI 接口返回错误 (HTTP {status}){ep_suffix}: {detail}"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    s = (raw_text or "").strip()
    if not s:
        raise ValueError("模型返回为空。")
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
        s = s.strip()
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            parsed, _end = decoder.raw_decode(s, idx)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    raise ValueError(f"无法解析模型返回的 JSON: {s[:200]}")


# ---------------------------------------------------------------------------
# Audio Digest & WAV Encoding Helpers (Zero ffmpeg needed)
# ---------------------------------------------------------------------------


def _encode_pcm16_wav_bytes(audio_2d: np.ndarray, sr: int) -> bytes:
    arr = np.asarray(audio_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("无效音频声道维度")
    if not bool(np.all(np.isfinite(arr))):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    n_channels = min(2, arr.shape[1])
    arr = arr[:, :n_channels]
    # Gentle headroom guard without altering relative dynamics
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.99:
        arr = arr * (0.98 / peak)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _resample_if_needed(data_2d: np.ndarray, orig_sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if orig_sr <= target_sr or data_2d.shape[0] < 32:
        return data_2d, orig_sr
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = signal.resample_poly(data_2d, up, down, axis=0)
    return resampled, int(target_sr)


def build_clip_wav_bytes_for_ai(clip_path: Path, max_bytes: int = 10 * 1024 * 1024) -> tuple[bytes, str]:
    """
    Prepare single slice audio for Gemini while preserving stereo channels if present
    (stereo differences carry key reverb & double-vocal cues).
    """
    if clip_path.suffix.lower() == ".wav" and clip_path.stat().st_size <= max_bytes:
        return clip_path.read_bytes(), "audio/wav"
    data, sr = sf.read(str(clip_path), dtype="float64", always_2d=True)
    data, sr = _resample_if_needed(data, int(sr), 24000)
    return _encode_pcm16_wav_bytes(data, sr), "audio/wav"


def extract_stem_digest_wav(
    stem_path: Path,
    target_sr: int = 24000,
    max_total_sec: float = 34.0,
) -> tuple[bytes, list[dict[str, Any]]]:
    """
    Extract up to 3 representative **stereo** vocal windows from a full separated song stem:
      1) Early verse window (~10s)
      2) Loudest chorus / dense vocal peak (~13s) -> strongly catches harmonies/doubling
      3) Late phrase + phrase-release gap (~11s) -> catches trailing reverb decay

    Preserves 2 channels (stereo) so L-R reverb tails and wide harmonies remain completely audible.
    For tracks <= 42s, encodes the entire track cleanly without skipping.
    """
    data, sr = sf.read(str(stem_path), dtype="float64", always_2d=True)
    sr = int(sr)
    n_samples, n_channels = data.shape
    if sr <= 0 or n_samples == 0:
        raise ValueError("空音频文件，无法提取摘要。")

    dur = float(n_samples) / float(sr)
    if n_channels > 2:
        data = data[:, :2]

    # Short track: keep full content
    if dur <= max_total_sec + 8.0:
        res_data, out_sr = _resample_if_needed(data, sr, target_sr)
        return _encode_pcm16_wav_bytes(res_data, out_sr), [
            {"label": "完整干音", "start_sec": 0.0, "end_sec": round(dur, 1)}
        ]

    mono = np.mean(data, axis=1, dtype=np.float64)
    mono_ac = mono - float(np.mean(mono))
    rms_db, _w, hop_len = _compute_frame_rms_db(mono_ac, sr, 0.025, 0.010)
    hop_sec = float(hop_len) / float(sr)
    peak_rms = float(np.percentile(rms_db, 95)) if rms_db.size > 0 else -80.0
    act_mask = rms_db > max(-45.0, peak_rms - 28.0)

    # Convert active frames into 1s resolution loudness score to find verse/chorus/tail
    win_spec = [
        ("主歌前中段", 0.0, 0.38, 10.0),
        ("副歌高能段", 0.28, 0.72, 13.0),
        ("后半段+尾音释放", 0.65, 1.0, 11.0),
    ]

    chosen_spans: list[tuple[str, float, float]] = []

    def _overlaps(a0: float, a1: float) -> bool:
        for _, b0, b1 in chosen_spans:
            if min(a1, b1) - max(a0, b0) > 1.0:
                return True
        return False

    for label, frac_lo, frac_hi, seg_len in win_spec:
        lo_t = frac_lo * dur
        hi_t = max(lo_t + seg_len, frac_hi * dur)
        best_t = lo_t
        best_score = -1e9
        step_sec = 1.5
        cand_t = lo_t
        while cand_t <= max(lo_t, min(dur - seg_len, hi_t - seg_len)) + 0.01:
            c0 = max(0.0, cand_t)
            c1 = min(dur, c0 + seg_len)
            if _overlaps(c0, c1):
                cand_t += step_sec
                continue
            f0 = max(0, int(c0 / hop_sec))
            f1 = min(rms_db.size, int(c1 / hop_sec))
            if f1 > f0:
                act_frac = float(np.mean(act_mask[f0:f1]))
                med_e = float(np.percentile(rms_db[f0:f1], 75))
                # For late phrase segment, reward mix of singing + release gaps (0.55~0.85 active)
                if "尾音" in label:
                    balance = 1.0 - abs(act_frac - 0.72)
                    score = balance * 25.0 + med_e * 0.4
                else:
                    score = act_frac * 35.0 + med_e * 0.6
                if score > best_score:
                    best_score = score
                    best_t = c0
            cand_t += step_sec
        chosen_spans.append((label, best_t, min(dur, best_t + seg_len)))

    chosen_spans.sort(key=lambda x: x[1])
    res_data, out_sr = _resample_if_needed(data, sr, target_sr)
    gap = np.zeros((int(0.28 * out_sr), res_data.shape[1]), dtype=np.float64)
    fade_len = max(1, int(0.015 * out_sr))

    chunks: list[np.ndarray] = []
    seg_meta: list[dict[str, Any]] = []
    for idx, (label, t0, t1) in enumerate(chosen_spans):
        s0 = max(0, int(round(t0 * out_sr)))
        s1 = min(res_data.shape[0], int(round(t1 * out_sr)))
        if s1 <= s0:
            continue
        seg = res_data[s0:s1].copy()
        fl = min(fade_len, seg.shape[0] // 4)
        if fl > 1:
            ramp = np.linspace(0.0, 1.0, fl)[:, np.newaxis]
            seg[:fl] *= ramp
            seg[-fl:] *= ramp[::-1]
        if chunks:
            chunks.append(gap)
        chunks.append(seg)
        seg_meta.append({"label": label, "start_sec": round(t0, 1), "end_sec": round(t1, 1)})

    if not chunks:
        res_data, out_sr = _resample_if_needed(data[: min(n_samples, sr * 30)], sr, target_sr)
        return _encode_pcm16_wav_bytes(res_data, out_sr), [
            {"label": "前 30 秒", "start_sec": 0.0, "end_sec": round(min(30.0, dur), 1)}
        ]

    combined = np.vstack(chunks)
    return _encode_pcm16_wav_bytes(combined, out_sr), seg_meta


def prepare_full_stem_for_ai(
    stem_path: Path,
    protocol: str,
    max_inline_bytes: int = 12 * 1024 * 1024,
) -> tuple[bytes, str, bool]:
    """
    Prepare full stem audio bytes.
    Returns (audio_bytes, mime_type, needs_files_api).
    """
    ext = stem_path.suffix.lower()
    mime = _STEM_MIME_MAP.get(ext, "audio/wav")
    fsize = stem_path.stat().st_size

    if protocol in ("gemini_decisions", "gemini_native"):
        raw = stem_path.read_bytes()
        if fsize <= max_inline_bytes:
            return raw, mime, False
        # Can use Gemini Files API directly with raw file (no quality loss)
        return raw, mime, True

    # OpenAI compat does not have Google Files API; if > max_inline_bytes, compact to 16kHz PCM16 WAV
    if fsize <= max_inline_bytes and ext == ".wav":
        return stem_path.read_bytes(), "audio/wav", False
    data, sr = sf.read(str(stem_path), dtype="float64", always_2d=True)
    if data.shape[1] > 2:
        data = data[:, :2]
    data, sr = _resample_if_needed(data, int(sr), 16000)
    wav_bytes = _encode_pcm16_wav_bytes(data, sr)
    # If a very long song (>7 min) stereo 16kHz is still >18MB, downmix to mono 16kHz so it fits
    if len(wav_bytes) > 18 * 1024 * 1024 and data.shape[1] > 1:
        mono = np.mean(data, axis=1, keepdims=True)
        wav_bytes = _encode_pcm16_wav_bytes(mono, sr)
    return wav_bytes, "audio/wav", False


# ---------------------------------------------------------------------------
# Gemini REST & OpenAI-Compatible API Calls
# ---------------------------------------------------------------------------


def _normalize_model_id(model: str) -> str:
    m = (model or "").strip()
    if m.startswith("models/"):
        m = m[len("models/") :]
    return m


def _build_google_api_base(base_url: str, force_v1beta: bool = False) -> str:
    """
    Normalize a Google API or CF Worker reverse-proxy base URL into .../v1beta (or .../v1).
    Safely strips accidentally pasted leaf suffixes like /decisions, /models, /openai,
    /chat/completions so users pasting full endpoints don't hit double-path 404s.
    """
    u = (base_url or "https://generativelanguage.googleapis.com").strip().rstrip("/")
    for suffix in ("/chat/completions", "/decisions", "/models", "/openai/v1", "/openai"):
        if u.lower().endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    if force_v1beta:
        for ver in ("/v1beta", "/v1"):
            if u.lower().endswith(ver):
                u = u[: -len(ver)].rstrip("/")
        return f"{u}/v1beta"
    if u.lower().endswith("/v1beta") or u.lower().endswith("/v1"):
        return u
    return f"{u}/v1beta"


def _build_openai_api_base(base_url: str) -> str:
    """
    Normalize an OpenAI-compatible base URL into .../v1 (or preserve Google's .../v1beta/openai).
    """
    u = (base_url or "https://api.openai.com/v1").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if u.lower().endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    low = u.lower()
    if low.endswith("/v1") or low.endswith("/v1beta/openai") or low.endswith("/openai"):
        return u
    return f"{u}/v1"


def _gemini_upload_and_poll(
    base_url: str,
    api_key: str,
    audio_bytes: bytes,
    mime_type: str,
    display_name: str,
    proxy_url: str,
    timeout_sec: int,
) -> str:
    # Build upload root cleanly: if https://generativelanguage.googleapis.com -> /upload/v1beta/files
    v1beta_base = _build_google_api_base(base_url, force_v1beta=True)
    root = v1beta_base[: -len("/v1beta")]
    start_url = f"{root}/upload/v1beta/files"

    start_headers = {
        "x-goog-api-key": api_key,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(audio_bytes)),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "Content-Type": "application/json; charset=utf-8",
    }
    meta_body = json.dumps({"file": {"display_name": display_name[:120]}}, ensure_ascii=False).encode("utf-8")
    st, hdrs, raw = _http_request("POST", start_url, headers=start_headers, body=meta_body, proxy_url=proxy_url, timeout_sec=timeout_sec)
    if st not in (200, 201):
        raise RuntimeError(_format_api_error(st, raw))
    upload_url = (hdrs.get("x-goog-upload-url") or "").strip()
    if not upload_url:
        raise RuntimeError("Gemini Files API 未返回 x-goog-upload-url（当前中转站可能不支持大文件上传，请切换为「智能摘要」模式）。")
    up_parsed = urllib.parse.urlparse(upload_url)
    base_parsed = urllib.parse.urlparse(root)
    if up_parsed.scheme not in ("http", "https") or not up_parsed.hostname:
        raise RuntimeError("Gemini Files API 返回了非法的上传地址。")
    if base_parsed.scheme == "https" and up_parsed.scheme != "https":
        raise RuntimeError("安全限制：HTTPS 接口返回的上传地址禁止降级为明文 HTTP。")

    put_headers = {
        "Content-Length": str(len(audio_bytes)),
        "X-Goog-Upload-Offset": "0",
        "X-Goog-Upload-Command": "upload, finalize",
    }
    st2, _h2, raw2 = _http_request(
        "POST", upload_url, headers=put_headers, body=audio_bytes, proxy_url=proxy_url, timeout_sec=max(timeout_sec, 120)
    )
    if st2 not in (200, 201):
        raise RuntimeError(_format_api_error(st2, raw2))
    try:
        info = json.loads(raw2.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gemini Files API 返回了非 JSON 响应。") from exc
    fobj = info.get("file") or info
    file_uri = fobj.get("uri")
    file_name = fobj.get("name")
    if not file_uri:
        raise RuntimeError("Gemini Files API 未返回 fileUri。")

    # Wait if state is PROCESSING
    deadline = time.monotonic() + 30.0
    while fobj.get("state") == "PROCESSING" and time.monotonic() < deadline and file_name:
        time.sleep(0.8)
        poll_url = f"{root}/v1beta/{file_name}"
        pst, _ph, praw = _http_request(
            "GET", poll_url, headers={"x-goog-api-key": api_key}, proxy_url=proxy_url, timeout_sec=30
        )
        if pst == 200:
            try:
                polled = json.loads(praw.decode("utf-8", errors="replace"))
                fobj = polled.get("file") or polled
            except json.JSONDecodeError as exc:
                raise RuntimeError("Gemini Files API 状态轮询返回非 JSON 响应。") from exc
        elif pst >= 400:
            raise RuntimeError(_format_api_error(pst, praw))
    if fobj.get("state") == "FAILED":
        err_msg = (fobj.get("error") or {}).get("message") or "文件处理失败"
        raise RuntimeError(f"Gemini Files API 文件处理失败: {err_msg}")
    if fobj.get("state") == "PROCESSING":
        raise RuntimeError("Gemini Files API 处理音频超时（30s 仍处于 PROCESSING）。")
    return str(file_uri)


def _gemini_delete_uploaded_file(base_url: str, api_key: str, file_uri: str, proxy_url: str) -> None:
    try:
        m = re.search(r"/files/([A-Za-z0-9_-]+)", file_uri)
        if not m:
            return
        v1beta_base = _build_google_api_base(base_url, force_v1beta=True)
        root = v1beta_base[: -len("/v1beta")]
        del_url = f"{root}/v1beta/files/{m.group(1)}"
        _http_request("DELETE", del_url, headers={"x-goog-api-key": api_key}, proxy_url=proxy_url, timeout_sec=15)
    except Exception as exc:
        logging.getLogger(__name__).warning("Failed to delete temporary Gemini file %s: %s", file_uri, exc)


def _invoke_gemini_decisions(
    cfg: dict[str, Any],
    context_text: str,
    questions: dict[str, dict[str, Any]],
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/wav",
    use_files_api: bool = False,
    display_name: str = "audio.wav",
    audio_duration_sec: float = 0.0,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    Call Google Gemini Decisions API (POST /v1beta/decisions) with System-1 decision
    models (gemini-decision-2 / gemini-decision-1). Zero output tokens generated.
    Automatically paces against RPM / TPM / RPD limits and retries HTTP 429 cleanly.
    """
    api_key = str(cfg.get("api_key") or "").strip()
    if not api_key:
        raise ValueError("尚未配置 Gemini API Key，请先打开右上角「设置 → 模型与接口」填入 Key。")

    base_url = str(cfg.get("base_url") or "https://generativelanguage.googleapis.com").rstrip("/")
    model = _normalize_model_id(str(cfg.get("model") or "gemini-decision-2"))
    proxy_url = str(cfg.get("proxy_url") or "").strip()
    timeout_sec = max(5, min(300, int(cfg.get("timeout_sec") or 90)))
    rpm_limit = int(cfg.get("rpm_limit", 200) if cfg.get("rpm_limit") is not None else 200)
    tpm_limit = int(cfg.get("tpm_limit", 50000) if cfg.get("tpm_limit") is not None else 50000)
    rpd_limit = int(cfg.get("rpd_limit", 10000) if cfg.get("rpd_limit") is not None else 10000)
    v1beta_base = _build_google_api_base(base_url, force_v1beta=True)
    endpoint = f"{v1beta_base}/decisions"

    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "x-goog-api-key": api_key,
    }

    q_chars = len(context_text) + len(json.dumps(questions, ensure_ascii=False))
    est_tokens = _estimate_request_tokens(q_chars, audio_duration_sec=audio_duration_sec, is_decisions=True)

    uploaded_uri: str | None = None
    try:
        input_blocks: list[dict[str, Any]] = []
        if context_text.strip():
            input_blocks.append({"type": "text", "text": context_text.rstrip() + "\n"})
        if audio_bytes is not None:
            if use_files_api:
                uploaded_uri = _gemini_upload_and_poll(
                    base_url, api_key, audio_bytes, audio_mime, display_name, proxy_url, timeout_sec
                )
                input_blocks.append({"type": "audio", "uri": uploaded_uri, "mime_type": audio_mime})
            else:
                input_blocks.append(
                    {
                        "type": "audio",
                        "data": base64.b64encode(audio_bytes).decode("ascii"),
                        "mime_type": audio_mime,
                    }
                )

        payload = {
            "model": model,
            "input": input_blocks if len(input_blocks) != 1 or input_blocks[0].get("type") != "text" else input_blocks[0]["text"],
            "questions": questions,
        }
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        backoffs = (12.0, 24.0, 42.0)
        status = 0
        resp_h: dict[str, str] = {}
        raw = b""
        for attempt in range(len(backoffs) + 1):
            rid = RATE_LIMITER.acquire(
                model=model,
                est_tokens=est_tokens,
                rpm_limit=rpm_limit,
                tpm_limit=tpm_limit,
                rpd_limit=rpd_limit,
                cancel_check=cancel_check,
            )
            try:
                status, resp_h, raw = _http_request(
                    "POST",
                    endpoint,
                    headers=headers,
                    body=body_bytes,
                    proxy_url=proxy_url,
                    timeout_sec=timeout_sec,
                )
            except Exception:
                RATE_LIMITER.release(model, rid, is_429=False)
                raise

            if status == 429:
                wait_s = _parse_retry_after_sec(resp_h, backoffs[min(attempt, len(backoffs) - 1)])
                RATE_LIMITER.release(model, rid, is_429=True, retry_after_sec=wait_s)
                if attempt < len(backoffs):
                    RATE_LIMITER._sleep_cooperative(wait_s, cancel_check)
                    continue
                raise RuntimeError(_format_api_error(status, raw, endpoint=endpoint, protocol="gemini_decisions"))

            if status == 200:
                try:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
                        raise RuntimeError(f"Gemini Decisions API 返回格式异常: {raw[:200]!r}")
                    usage = data.get("usage") or {}
                    actual_tok = int(usage.get("total_input_tokens") or usage.get("total_tokens") or est_tokens)
                except Exception:
                    RATE_LIMITER.release(model, rid, is_429=False)
                    raise
                RATE_LIMITER.reconcile(model, rid, actual_tok)
                return data

            RATE_LIMITER.release(model, rid, is_429=False)
            break

        if status == 404:
            raw_txt = raw.decode("utf-8", errors="replace")
            if "model" in raw_txt.lower():
                raise RuntimeError(
                    f"接口 {endpoint} 已连通，但模型「{model}」不支持 Decisions API (HTTP 404: {_format_api_error(status, raw)})。"
                    "提示：/v1beta/decisions 仅支持带 createDecision 能力的专用决策模型（如 gemini-decision-2 / gemini-decision-1）；"
                    f"若要使用「{model}」这类通用模型，请将「接口协议类型」改为第 2 项「Google 生成式 REST (:generateContent)」。"
                )
            raise RuntimeError(
                f"上游接口返回 404（{endpoint} 路径不存在）。提示：/v1beta/decisions 为 Google 官方 Decisions API 专用端点，"
                f"若当前中转站不支持该路径，请改用官方地址或透明反代（如 CF Worker）。原始返回: {_format_api_error(status, raw, endpoint=endpoint, protocol='gemini_decisions')}"
            )
        raise RuntimeError(_format_api_error(status, raw, endpoint=endpoint, protocol="gemini_decisions"))
    finally:
        if uploaded_uri:
            _gemini_delete_uploaded_file(base_url, api_key, uploaded_uri, proxy_url)


def _invoke_multimodal_json(
    cfg: dict[str, Any],
    prompt_text: str,
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/wav",
    response_schema: dict[str, Any] | None = None,
    use_files_api: bool = False,
    display_name: str = "audio.wav",
) -> dict[str, Any]:
    api_key = str(cfg.get("api_key") or "").strip()
    if not api_key:
        raise ValueError("尚未配置 Gemini API Key，请先打开右上角「设置 → 模型与接口」填入 Key。")

    protocol = str(cfg.get("protocol") or "gemini_decisions").strip()
    if protocol not in ("gemini_native", "openai_compat"):
        raise ValueError(f"不支持的生成式接口协议: {protocol}")
    base_url = str(cfg.get("base_url") or "https://generativelanguage.googleapis.com").rstrip("/")
    model = _normalize_model_id(str(cfg.get("model") or "gemini-decision-2"))
    proxy_url = str(cfg.get("proxy_url") or "").strip()
    timeout_sec = max(5, min(300, int(cfg.get("timeout_sec") or 90)))
    rpm_limit = int(cfg.get("rpm_limit", 200) if cfg.get("rpm_limit") is not None else 200)
    tpm_limit = int(cfg.get("tpm_limit", 50000) if cfg.get("tpm_limit") is not None else 50000)
    rpd_limit = int(cfg.get("rpd_limit", 10000) if cfg.get("rpd_limit") is not None else 10000)
    est_tokens = _estimate_request_tokens(len(prompt_text), audio_duration_sec=10.0 if audio_bytes else 0.0, is_decisions=False)

    if model.lower().startswith("gemini-decision"):
        raise ValueError(
            f"模型「{model}」是 Google 专用决策模型，仅支持第一项协议「Google Gemini Decisions API (/v1beta/decisions)」。"
            "使用 Cloudflare Worker 等透明反代中转 Google AI Studio 时，也请选第一项「Google Gemini Decisions API」，"
            "不要选「OpenAI 兼容聚合站」或「generateContent」。"
        )

    if protocol == "gemini_native":
        v1beta_base = _build_google_api_base(base_url, force_v1beta=False)
        endpoint = f"{v1beta_base}/models/{urllib.parse.quote(model, safe='')}:generateContent"
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "x-goog-api-key": api_key,
        }

        uploaded_uri: str | None = None
        try:
            parts: list[dict[str, Any]] = []
            if audio_bytes is not None:
                if use_files_api:
                    uploaded_uri = _gemini_upload_and_poll(
                        base_url, api_key, audio_bytes, audio_mime, display_name, proxy_url, timeout_sec
                    )
                    parts.append({"fileData": {"mimeType": audio_mime, "fileUri": uploaded_uri}})
                else:
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": audio_mime,
                                "data": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        }
                    )
            parts.append({"text": prompt_text})

            gen_cfg: dict[str, Any] = {"responseMimeType": "application/json"}
            if response_schema:
                gen_cfg["responseSchema"] = response_schema

            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            }
            rid = RATE_LIMITER.acquire(
                model=model,
                est_tokens=est_tokens,
                rpm_limit=rpm_limit,
                tpm_limit=tpm_limit,
                rpd_limit=rpd_limit,
            )
            status = 0
            try:
                status, _h, raw = _http_request(
                    "POST",
                    endpoint,
                    headers=headers,
                    body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    proxy_url=proxy_url,
                    timeout_sec=timeout_sec,
                )

                # Fallback cleanly if a custom relay rejects responseSchema / responseMimeType
                if status == 400 and response_schema is not None:
                    payload["generationConfig"] = {"responseMimeType": "application/json"}
                    status, _h, raw = _http_request(
                        "POST",
                        endpoint,
                        headers=headers,
                        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        proxy_url=proxy_url,
                        timeout_sec=timeout_sec,
                    )
                if status == 400:
                    payload.pop("generationConfig", None)
                    status, _h, raw = _http_request(
                        "POST",
                        endpoint,
                        headers=headers,
                        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        proxy_url=proxy_url,
                        timeout_sec=timeout_sec,
                    )

                if status == 429:
                    RATE_LIMITER.release(model, rid, is_429=True, retry_after_sec=15.0)
                    raise RuntimeError(_format_api_error(status, raw, endpoint=endpoint, protocol="gemini_native"))
                if status != 200:
                    RATE_LIMITER.release(model, rid, is_429=False)
                    raise RuntimeError(_format_api_error(status, raw, endpoint=endpoint, protocol="gemini_native"))

                data = json.loads(raw.decode("utf-8", errors="replace"))
                cands = data.get("candidates") or []
                if not cands:
                    fb = data.get("promptFeedback") or {}
                    raise RuntimeError(f"Gemini 未返回候选结果: {json.dumps(fb, ensure_ascii=False)}")
                resp_parts = (cands[0].get("content") or {}).get("parts") or []
                text_chunks = [str(p.get("text") or "") for p in resp_parts if p.get("text") and not p.get("thought")]
                if not text_chunks:
                    text_chunks = [str(p.get("text") or "") for p in resp_parts if p.get("text")]
                parsed_obj = _extract_json_object("\n".join(text_chunks))
                usage_meta = data.get("usageMetadata") or {}
                actual_tok = int(usage_meta.get("totalTokenCount") or est_tokens)
                RATE_LIMITER.reconcile(model, rid, actual_tok)
                return parsed_obj
            except Exception:
                if status == 200 or status == 0:
                    RATE_LIMITER.release(model, rid, is_429=False)
                raise
        finally:
            if uploaded_uri:
                _gemini_delete_uploaded_file(base_url, api_key, uploaded_uri, proxy_url)

    else:
        # OpenAI-compatible multimodal endpoint
        v1_base = _build_openai_api_base(base_url)
        endpoint = f"{v1_base}/chat/completions"
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {api_key}",
        }
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if audio_bytes is not None:
            fmt = audio_mime.split("/")[-1]
            if fmt == "mpeg":
                fmt = "mp3"
            content.append(
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": base64.b64encode(audio_bytes).decode("ascii"),
                        "format": fmt,
                    },
                }
            )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_object"},
        }
        rid = RATE_LIMITER.acquire(
            model=model,
            est_tokens=est_tokens,
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            rpd_limit=rpd_limit,
        )
        status = 0
        try:
            status, _h, raw = _http_request(
                "POST",
                endpoint,
                headers=headers,
                body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                proxy_url=proxy_url,
                timeout_sec=timeout_sec,
            )
            if status == 400:
                payload.pop("response_format", None)
                status, _h, raw = _http_request(
                    "POST",
                    endpoint,
                    headers=headers,
                    body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    proxy_url=proxy_url,
                    timeout_sec=timeout_sec,
                )
            if status == 429:
                RATE_LIMITER.release(model, rid, is_429=True, retry_after_sec=15.0)
                raise RuntimeError(_format_api_error(status, raw, endpoint=endpoint, protocol="openai_compat"))
            if status != 200:
                RATE_LIMITER.release(model, rid, is_429=False)
                raise RuntimeError(_format_api_error(status, raw, endpoint=endpoint, protocol="openai_compat"))
            data = json.loads(raw.decode("utf-8", errors="replace"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("OpenAI 兼容接口未返回 choices。")
            msg_content = (choices[0].get("message") or {}).get("content")
            if isinstance(msg_content, list):
                txt = "\n".join(str(x.get("text") or "") for x in msg_content if isinstance(x, dict))
            else:
                txt = str(msg_content or "")
            parsed_obj = _extract_json_object(txt)
            usage_meta = data.get("usage") or {}
            actual_tok = int(usage_meta.get("total_tokens") or est_tokens)
            RATE_LIMITER.reconcile(model, rid, actual_tok)
            return parsed_obj
        except Exception:
            if status == 200 or status == 0:
                RATE_LIMITER.release(model, rid, is_429=False)
            raise


def fetch_upstream_models(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Transparently GET the upstream /models endpoint and pass through ALL returned models
    without injecting hardcoded guesses or silently dropping custom relay models.
    """
    api_key = str(cfg.get("api_key") or "").strip()
    if not api_key:
        raise ValueError("请先填写 API Key 再拉取上游模型列表。")
    protocol = str(cfg.get("protocol") or "gemini_decisions").strip()
    base_url = str(cfg.get("base_url") or "https://generativelanguage.googleapis.com").rstrip("/")
    proxy_url = str(cfg.get("proxy_url") or "").strip()
    timeout_sec = min(45, int(cfg.get("timeout_sec") or 45))

    if protocol in ("gemini_decisions", "gemini_native"):
        v1beta_base = _build_google_api_base(base_url, force_v1beta=(protocol == "gemini_decisions"))
        url = f"{v1beta_base}/models?pageSize=1000"
        headers = {"x-goog-api-key": api_key}
    else:
        v1_base = _build_openai_api_base(base_url)
        url = f"{v1_base}/models"
        headers = {"Authorization": f"Bearer {api_key}"}

    st, _h, raw = _http_request("GET", url, headers=headers, proxy_url=proxy_url, timeout_sec=timeout_sec)
    if st != 200:
        raise RuntimeError(_format_api_error(st, raw, endpoint=url, protocol=protocol))

    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Parse Google-style {"models": [...]}
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        mid = _normalize_model_id(str(m.get("name") or m.get("id") or ""))
        if not mid or mid in seen:
            continue
        seen.add(mid)
        disp = str(m.get("displayName") or "").strip()
        methods = [str(mt) for mt in (m.get("supportedGenerationMethods") or []) if mt]
        out.append(
            {
                "id": mid,
                "label": f"{disp} ({mid})" if disp and disp != mid else mid,
                "display_name": disp,
                "methods": methods,
            }
        )

    # Parse OpenAI-style {"data": [...]} (also handles relays returning OpenAI schema)
    for m in data.get("data") or []:
        if not isinstance(m, dict):
            continue
        mid = _normalize_model_id(str(m.get("id") or m.get("name") or ""))
        if not mid or mid in seen:
            continue
        seen.add(mid)
        owner = str(m.get("owned_by") or "").strip()
        out.append(
            {
                "id": mid,
                "label": mid,
                "display_name": owner,
                "methods": [],
            }
        )

    return {"endpoint": url, "models": out}


def list_available_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return fetch_upstream_models(cfg)["models"]


def test_ai_connection(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    protocol = str(cfg.get("protocol") or "gemini_decisions")
    if protocol == "gemini_decisions":
        res = _invoke_gemini_decisions(
            cfg,
            context_text="System readiness check: dry solo vocal pipeline ready.",
            questions={
                "is_ready": {
                    "type": "noul",
                    "instructions": "Does the input indicate the system readiness check is ready?",
                    "criteria": {
                        "true_description": "The input indicates ready status.",
                        "false_description": "The input indicates failure or error.",
                    },
                }
            },
            audio_bytes=None,
        )
        ans = (res.get("answers") or {}).get("is_ready") or {}
        usage = res.get("usage") or {}
        return {
            "ok": True,
            "protocol": protocol,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "model": cfg.get("model"),
            "noul": ans.get("noul"),
            "confidence": ans.get("confidence"),
            "output_tokens": usage.get("total_output_tokens", 0),
            "response": res,
        }

    res = _invoke_multimodal_json(
        cfg,
        prompt_text='请仅回复严格 JSON：{"ok": true, "status": "ready"}',
        audio_bytes=None,
    )
    return {
        "ok": True,
        "protocol": protocol,
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "model": cfg.get("model"),
        "response": res,
    }


# ---------------------------------------------------------------------------
# High-Level Decision Analyzers (Separated Stems & Review Slices)
# ---------------------------------------------------------------------------

_STEM_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "reverb_level": {"type": "STRING", "enum": ["none", "slight", "moderate", "heavy"]},
        "reverb_score": {"type": "INTEGER"},
        "harmony_level": {"type": "STRING", "enum": ["none", "partial", "heavy"]},
        "bgm_bleed": {"type": "STRING", "enum": ["none", "slight", "obvious"]},
        "recommendation": {"type": "STRING", "enum": ["keep_clean", "caution_partial", "reject_dirty"]},
        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
        "summary": {"type": "STRING"},
    },
    "required": [
        "reverb_level",
        "reverb_score",
        "harmony_level",
        "bgm_bleed",
        "recommendation",
        "confidence",
        "summary",
    ],
}

_CLIP_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "suggested_label": {
            "type": "STRING",
            "enum": ["A_主力", "B_备选", "C_干净高音", "Trash_淘汰"],
        },
        "reverb_risk": {"type": "STRING", "enum": ["none", "slight", "heavy"]},
        "harmony_risk": {"type": "STRING", "enum": ["none", "suspected", "obvious"]},
        "tight_or_tune_risk": {"type": "STRING", "enum": ["none", "tight_vocal", "autotune_or_ele"]},
        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
        "reason": {"type": "STRING"},
    },
    "required": [
        "suggested_label",
        "reverb_risk",
        "harmony_risk",
        "tight_or_tune_risk",
        "confidence",
        "reason",
    ],
}


def _conf_tier(conf: float) -> str:
    if conf >= 0.80:
        return "high"
    if conf >= 0.58:
        return "medium"
    return "low"


def _top_score_level(ans: dict[str, Any], default_idx: int = 1) -> tuple[int, float, float]:
    probs = ans.get("probabilities") or {}
    top_idx = default_idx
    if probs:
        try:
            top_idx = int(max(probs.items(), key=lambda kv: float(kv[1]))[0])
        except (TypeError, ValueError):
            top_idx = default_idx
    score_raw = ans.get("score")
    conf_raw = ans.get("confidence")
    try:
        score = float(default_idx if score_raw is None else score_raw)
    except (TypeError, ValueError):
        score = float(default_idx)
    try:
        conf = float(0.5 if conf_raw is None else conf_raw)
    except (TypeError, ValueError):
        conf = 0.5
    return top_idx, score, conf


def _interpret_stem_decisions(
    answers: dict[str, Any],
    usage: dict[str, Any],
    audio_mode: str,
    segments_meta: list[dict[str, Any]],
    model_name: str,
    reverb_reject_threshold: float = 0.85,
) -> dict[str, Any]:
    rev_ans = answers.get("reverb_severity") or {}
    rev_noul = answers.get("has_reverb") or {}
    harm_ans = answers.get("harmony_presence") or {}
    bgm_ans = answers.get("bgm_bleed_level") or {}
    verd_ans = answers.get("stem_verdict") or {}

    rev_idx, rev_weighted, rev_conf = _top_score_level(rev_ans, default_idx=1)
    rev_idx = max(0, min(3, rev_idx))
    reverb_level = ("none", "slight", "moderate", "heavy")[rev_idx]
    reverb_score = max(0, min(10, int(round((rev_weighted / 3.0) * 10.0))))
    p_reverb = float(rev_noul.get("noul") or 0.0)

    harmony_level = str(harm_ans.get("choice") or "none")
    if harmony_level not in ("none", "partial", "heavy"):
        harmony_level = "partial"
    harm_probs = harm_ans.get("probabilities") or {}
    p_harm = float(harm_probs.get(harmony_level, harm_ans.get("confidence") or 0.5))

    bgm_bleed = str(bgm_ans.get("choice") or "none")
    if bgm_bleed not in ("none", "slight", "obvious"):
        bgm_bleed = "none"
    bgm_probs = bgm_ans.get("probabilities") or {}
    p_bgm = float(bgm_probs.get(bgm_bleed, bgm_ans.get("confidence") or 0.5))

    recommendation = str(verd_ans.get("choice") or "caution_partial")
    if recommendation not in ("keep_clean", "caution_partial", "reject_dirty"):
        recommendation = "caution_partial"

    # Atomic checks composed in code: enforce dry-vocal training redlines deterministically
    r_thresh = max(0.50, min(0.98, float(reverb_reject_threshold or 0.85)))
    if reverb_level == "heavy" or harmony_level == "heavy" or bgm_bleed == "obvious" or p_reverb >= r_thresh:
        recommendation = "reject_dirty"
    elif reverb_level == "moderate" and recommendation == "keep_clean":
        recommendation = "reject_dirty" if rev_weighted >= 1.85 else "caution_partial"
    elif (harmony_level == "partial" or bgm_bleed == "slight" or reverb_level == "slight") and recommendation == "keep_clean":
        if harmony_level == "partial" or bgm_bleed == "slight":
            recommendation = "caution_partial"

    verdict_conf = float(verd_ans.get("confidence") or min(rev_conf, float(harm_ans.get("confidence") or 0.6)))
    rev_cn = {"none": "无混响", "slight": "微弱自然房混", "moderate": "明显混响", "heavy": "重度混响"}[reverb_level]
    harm_cn = {"none": "无和声", "partial": "局部和声/叠音", "heavy": "大段和声/双声部"}[harmony_level]
    bgm_cn = {"none": "无伴奏残留", "slight": "轻微伴奏残留", "obvious": "明显伴奏泄露"}[bgm_bleed]
    summary = (
        f"Decision 校准判定：{rev_cn} (评分 {reverb_score}/10, 混响概率 {p_reverb:.0%}) · "
        f"{harm_cn} ({p_harm:.0%}) · {bgm_cn} ({p_bgm:.0%}) · 置信度 {verdict_conf:.0%}"
    )

    return {
        "reverb_level": reverb_level,
        "reverb_score": reverb_score,
        "harmony_level": harmony_level,
        "bgm_bleed": bgm_bleed,
        "recommendation": recommendation,
        "confidence": _conf_tier(verdict_conf),
        "summary": summary,
        "audio_mode": audio_mode,
        "digest_segments": segments_meta,
        "decision_probs": {
            "has_reverb_noul": round(p_reverb, 4),
            "reverb_score_0_3": round(rev_weighted, 4),
            "harmony_probs": harm_probs,
            "bgm_probs": bgm_probs,
            "verdict_probs": verd_ans.get("probabilities") or {},
            "input_tokens": usage.get("total_input_tokens", 0),
            "output_tokens": usage.get("total_output_tokens", 0),
        },
        "model": model_name,
        "analyzed_at": now_iso(),
    }


def _interpret_clip_decisions(
    answers: dict[str, Any],
    usage: dict[str, Any],
    f0_hz: float,
    eff_high_f0_hz: float,
    model_name: str,
) -> dict[str, Any]:
    rev_ans = answers.get("reverb_risk") or {}
    harm_ans = answers.get("harmony_risk") or {}
    tune_ans = answers.get("tight_or_tune") or {}
    nat_ans = answers.get("vocal_naturalness") or {}
    bkt_ans = answers.get("clip_bucket") or {}

    reverb_risk = str(rev_ans.get("choice") or "none")
    if reverb_risk not in ("none", "slight", "heavy"):
        reverb_risk = "slight"
    harmony_risk = str(harm_ans.get("choice") or "none")
    if harmony_risk not in ("none", "suspected", "obvious"):
        harmony_risk = "none"
    tune_risk = str(tune_ans.get("choice") or "none")
    if tune_risk not in ("none", "tight_vocal", "autotune_or_ele"):
        tune_risk = "none"

    _nat_idx, nat_score, nat_conf = _top_score_level(nat_ans, default_idx=2)
    bkt_choice = str(bkt_ans.get("choice") or "bucket_b")
    bkt_map = {
        "bucket_a": "A_主力",
        "bucket_b": "B_备选",
        "bucket_c": "C_干净高音",
        "bucket_trash": "Trash_淘汰",
    }
    label = bkt_map.get(bkt_choice, "B_备选")

    # Deterministic composition enforcing clean vocal dataset redlines
    if reverb_risk == "heavy" or harmony_risk == "obvious" or tune_risk == "autotune_or_ele":
        label = "Trash_淘汰"
    elif f0_hz > eff_high_f0_hz and label == "A_主力":
        label = "C_干净高音"
    elif f0_hz > 0 and f0_hz <= eff_high_f0_hz and label == "C_干净高音":
        label = "A_主力"

    bkt_conf = float(bkt_ans.get("confidence") or nat_conf or 0.6)
    rev_cn = {"none": "无混响", "slight": "微弱房混", "heavy": "重度混响"}[reverb_risk]
    harm_cn = {"none": "无和声", "suspected": "疑似微和声", "obvious": "明显双声部/和声"}[harmony_risk]
    tune_cn = {"none": "气息自然", "tight_vocal": "偏紧偏实", "autotune_or_ele": "有电音/修音感"}[tune_risk]

    reason = (
        f"Decision 建议 {label} (置信 {bkt_conf:.0%}) · 自然度 {nat_score:.1f}/3.0 · "
        f"{rev_cn} · {harm_cn} · {tune_cn}"
    )

    return {
        "suggested_label": label,
        "reverb_risk": reverb_risk,
        "harmony_risk": harmony_risk,
        "tight_or_tune_risk": tune_risk,
        "confidence": _conf_tier(bkt_conf),
        "reason": reason,
        "decision_probs": {
            "naturalness_0_3": round(nat_score, 4),
            "bucket_probs": bkt_ans.get("probabilities") or {},
            "reverb_probs": rev_ans.get("probabilities") or {},
            "harmony_probs": harm_ans.get("probabilities") or {},
            "tune_probs": tune_ans.get("probabilities") or {},
            "input_tokens": usage.get("total_input_tokens", 0),
            "output_tokens": usage.get("total_output_tokens", 0),
        },
        "model": model_name,
        "analyzed_at": now_iso(),
    }


def inspect_separated_stem(
    stem_path: Path,
    rel_path: str,
    cpu_meta: dict[str, Any],
    cfg: dict[str, Any],
    audio_mode: str = "smart_digest",
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    Analyze a newly separated vocal stem track for residual reverb, backing harmonies/doubling,
    and BGM bleed using Gemini multimodal audio + CPU stereo/tail telemetry.
    """
    protocol = str(cfg.get("protocol") or "gemini_decisions")
    use_files_api = False
    segments_meta: list[dict[str, Any]] = []

    if audio_mode == "full_track":
        audio_bytes, audio_mime, use_files_api = prepare_full_stem_for_ai(stem_path, protocol=protocol)
        scope_note = f"本音频为完整整首歌干音（总长 {cpu_meta.get('duration_sec', 0)} 秒）。"
        segments_meta = [{"label": "完整整首", "start_sec": 0.0, "end_sec": float(cpu_meta.get("duration_sec") or 0.0)}]
    else:
        audio_bytes, segments_meta = extract_stem_digest_wav(stem_path)
        audio_mime = "audio/wav"
        seg_desc = "；".join(
            f"{s['label']}({s['start_sec']}s~{s['end_sec']}s)" for s in segments_meta
        )
        scope_note = f"本音频为从整首干音中抽取的立体声精华片段（拼接顺序：{seg_desc}，已保留完整左右声道差异）。"

    sm = cpu_meta.get("side_mid_db")
    td = cpu_meta.get("tail_decay_db")
    hf = cpu_meta.get("hf_cutoff_hz")
    sm_str = f"{sm} dB" if sm is not None else "单声道(无S/M)"
    td_str = f"{td} dB" if td is not None else "未知"

    if protocol == "gemini_decisions":
        telemetry = {
            "task": "Separated vocal stem pre-slicing dry/clean QC",
            "file": rel_path,
            "audio_scope": scope_note,
            "channels": cpu_meta.get("channels", 1),
            "duration_sec": cpu_meta.get("duration_sec", 0),
            "hf_cutoff_hz": hf,
            "side_mid_db": sm,
            "tail_decay_db": td,
            "note": "Side/Mid < -22dB usually indicates dry mono lead; > -16dB often indicates stereo reverb or wide harmonies. Judge strictly by listening to the attached audio.",
        }
        questions = {
            "reverb_severity": {
                "type": "score",
                "instructions": "Listen closely to the separated vocal audio. Rate how much artificial reverb, hall echo, room ambience, or spatial tail remains on the voice.",
                "criteria": [
                    "Ultra-dry close-mic vocal with zero noticeable room echo, reverb tail, or spatial wash.",
                    "Mostly dry lead vocal with only tiny natural room ambience that does not blur syllables or vocal endings.",
                    "Noticeable room, hall, or KTV reverb tails clearly audible around phrases and pauses.",
                    "Heavy wet reverb, cathedral echo, or strong stereo delay washing out the dry vocal contour.",
                ],
            },
            "has_reverb": {
                "type": "noul",
                "instructions": "Does the separated vocal still contain noticeable artificial reverb, hall echo, or wet spatial delay tail unsuitable for clean dry vocal training?",
                "criteria": {
                    "true_description": "Audible reverb tail, wet room echo, or stereo spatial wash is present.",
                    "false_description": "Voice sounds dry and close-mic, with negligible or absent reverb.",
                },
            },
            "harmony_presence": {
                "type": "choice",
                "instructions": "Listen for backing vocals, chorus harmonies, unison/octave doubling, or vocal ad-libs overlapping the lead singing.",
                "criteria": {
                    "none": "Strictly solo single-voice lead vocal throughout the entire audio with no harmonies or doubling.",
                    "partial": "Mostly solo lead vocal, with harmony, doubling, or backing vocal overlap only in brief phrases or choruses.",
                    "heavy": "Frequent multi-voice harmonies, thick chorus doubling, or continuous backing choir layers across most sections.",
                },
            },
            "bgm_bleed_level": {
                "type": "choice",
                "instructions": "Listen for instrumental accompaniment leakage (drums, hi-hats, bass, guitar, piano, or synth pads) still audible behind or between vocal phrases.",
                "criteria": {
                    "none": "Clean vocal isolation with no audible drum, bass, chord, or instrumental bleed.",
                    "slight": "Very faint residual hi-hat/pad leakage barely audible only in silent gaps.",
                    "obvious": "Clear drums, guitar, piano, or synth accompaniment bleeding under the voice.",
                },
            },
            "stem_verdict": {
                "type": "choice",
                "instructions": "Based strictly on vocal training dataset standards requiring clean, dry, single-voice vocals, choose the overall screening recommendation for this track.",
                "criteria": {
                    "keep_clean": "Clean dry solo lead vocal ready to be sliced directly into training data.",
                    "caution_partial": "Overall usable dry vocal quality, with only brief local harmonies or light ambience needing manual trimming.",
                    "reject_dirty": "Reject from dataset due to obvious/heavy reverb, pervasive harmonies/doubling, or clear instrumental bleed.",
                },
            },
        }
        sent_audio_sec = sum(max(0.0, float(s.get("end_sec", 0)) - float(s.get("start_sec", 0))) for s in segments_meta)
        if sent_audio_sec <= 0:
            sent_audio_sec = float(cpu_meta.get("duration_sec") or 34.0)
        res = _invoke_gemini_decisions(
            cfg=cfg,
            context_text=json.dumps(telemetry, ensure_ascii=False),
            questions=questions,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            use_files_api=use_files_api,
            display_name=stem_path.name,
            audio_duration_sec=sent_audio_sec,
            cancel_check=cancel_check,
        )
        return _interpret_stem_decisions(
            answers=res.get("answers") or {},
            usage=res.get("usage") or {},
            audio_mode=audio_mode,
            segments_meta=segments_meta,
            model_name=str(cfg.get("model") or "gemini-decision-2"),
            reverb_reject_threshold=float(cfg.get("reverb_reject_threshold") or 0.85),
        )

    prompt = (
        "你是一位资深歌声/人声训练集质检工程师。现在我刚用人声分离模型从歌曲中提取出干音（准备切分成训练集），"
        "请你**直接仔细听这段音频本身**，判断它是否还残留【混响】、【和声/双声部/垫音】或【伴奏泄露】，辅助决定这首歌能否拿去切片训练。\n\n"
        f"音频说明：{scope_note}\n"
        f"辅助声学测量（供交叉参考，一切以你实际听到的听感为准）：\n"
        f"- 立体声旁侧声道占比 Side/Mid：{sm_str}（注：纯干单人主唱通常 <-22dB；立体声混响或左右声场和声常 >-16dB）\n"
        f"- 句尾停顿处残响衰减：{td_str}（数值越高说明尾音拖尾残响越大）\n"
        f"- 有效高频上限：{hf} Hz；立体声声道数：{cpu_meta.get('channels', 1)}\n\n"
        "判定原则（务必严格）：\n"
        "1. **混响 (reverb_level)**：干涩贴耳无空间感为 none；极微弱自然房混但完全不影响人声轮廓为 slight；"
        "能听出明显回声/大厅/KTV空间感为 moderate 或 heavy（moderate/heavy 会严重污染训练音色！）。\n"
        "2. **和声/叠音 (harmony_level)**：全程纯单人单声部主唱为 none；仅个别段落（如副歌某几句）有伴唱/八度叠音/和声为 partial；"
        "大段存在双声部或明显背景和声垫音为 heavy。\n"
        "3. **伴奏泄露 (bgm_bleed)**：鼓点、贝斯、吉他、钢琴或合成器残留。\n"
        "4. **综合建议 (recommendation)**：\n"
        "   - keep_clean：干声纯净、无明显混响与和声，可直接送去切片；\n"
        "   - caution_partial：整体较干，但局部有和声/轻微混响，需人工跳过问题段落后再切；\n"
        "   - reject_dirty：存在明显混响（moderate/heavy）、大段和声（heavy）或伴奏残留（obvious），建议整首拉黑不入库。\n\n"
        "请严格返回合法 JSON，字段要求如下：\n"
        '{\n'
        '  "reverb_level": "none" | "slight" | "moderate" | "heavy",\n'
        '  "reverb_score": 0到10整数(0最干，10重度混响),\n'
        '  "harmony_level": "none" | "partial" | "heavy",\n'
        '  "bgm_bleed": "none" | "slight" | "obvious",\n'
        '  "recommendation": "keep_clean" | "caution_partial" | "reject_dirty",\n'
        '  "confidence": "high" | "medium" | "low",\n'
        '  "summary": "1~2句简洁中文结论，点明混响大小、和声出现在哪类段落以及为什么给出该建议"\n'
        "}"
    )

    raw_res = _invoke_multimodal_json(
        cfg=cfg,
        prompt_text=prompt,
        audio_bytes=audio_bytes,
        audio_mime=audio_mime,
        response_schema=_STEM_SCHEMA,
        use_files_api=use_files_api,
        display_name=stem_path.name,
    )

    reverb_level = str(raw_res.get("reverb_level") or "moderate")
    if reverb_level not in ("none", "slight", "moderate", "heavy"):
        reverb_level = "moderate"
    harmony_level = str(raw_res.get("harmony_level") or "none")
    if harmony_level not in ("none", "partial", "heavy"):
        harmony_level = "partial"
    bgm_bleed = str(raw_res.get("bgm_bleed") or "none")
    if bgm_bleed not in ("none", "slight", "obvious"):
        bgm_bleed = "slight"
    recommendation = str(raw_res.get("recommendation") or "caution_partial")
    if recommendation not in ("keep_clean", "caution_partial", "reject_dirty"):
        recommendation = "caution_partial"
    confidence = str(raw_res.get("confidence") or "medium")
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"
    try:
        reverb_score = max(0, min(10, int(raw_res.get("reverb_score") or 0)))
    except (TypeError, ValueError):
        reverb_score = 5

    return {
        "reverb_level": reverb_level,
        "reverb_score": reverb_score,
        "harmony_level": harmony_level,
        "bgm_bleed": bgm_bleed,
        "recommendation": recommendation,
        "confidence": confidence,
        "summary": str(raw_res.get("summary") or "").strip() or "已完成 AI 音频质检",
        "audio_mode": audio_mode,
        "digest_segments": segments_meta,
        "model": cfg.get("model"),
        "analyzed_at": now_iso(),
    }


def advise_review_clip(
    clip_path: Path,
    item_meta: dict[str, Any],
    cfg: dict[str, Any],
    eff_high_f0_hz: float = 370.0,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    Ask Gemini decision model to inspect a single sliced WAV clip and provide a
    non-destructive suggestion (suggested_label + acoustic risk flags + calibrated reason).
    """
    protocol = str(cfg.get("protocol") or "gemini_decisions")
    audio_bytes, audio_mime = build_clip_wav_bytes_for_ai(clip_path)
    f0 = float(item_meta.get("median_f0_hz") or 0.0)
    note = hz_to_note_name(f0) if f0 > 0 else "--"
    hf = float(item_meta.get("hf_cutoff_hz") or 0.0)
    sm = item_meta.get("side_mid_db")
    td = item_meta.get("tail_decay_db")
    pc = item_meta.get("pc")

    if protocol == "gemini_decisions":
        clip_ctx = {
            "task": "Audio blind review clip quality triage",
            "rel_path": item_meta.get("rel_path", clip_path.name),
            "song_group": item_meta.get("song_group", "--"),
            "duration_sec": item_meta.get("duration_sec", 0),
            "median_f0_hz": f0,
            "note": note,
            "high_pitch_cutoff_hz": round(eff_high_f0_hz, 1),
            "is_above_high_cutoff": bool(f0 > eff_high_f0_hz),
            "hf_cutoff_hz": round(hf, 0),
            "active_vocal_ratio": item_meta.get("active_vocal_ratio"),
            "max_clip_run": item_meta.get("max_clip_run", 0),
            "external_pc": pc,
            "side_mid_db": sm,
            "tail_decay_db": td,
            "domain_rules": (
                "1) Preserve natural breathiness and relaxed vocal transitions (prefer A_main over tight/strained belts). "
                "2) Livestream AAC 14-16kHz sources are acceptable—NEVER penalize hf_cutoff_hz > 11500Hz. "
                "3) High-pitch clips above cutoff: keep as C_clean_high only if natural and free of Auto-Tune/robotic pitch artifacts."
            ),
        }
        questions = {
            "reverb_risk": {
                "type": "choice",
                "instructions": "Evaluate residual reverb or spatial room echo audible in the vocal clip.",
                "criteria": {
                    "none": "Dry, close-mic voice with virtually no reverb tail.",
                    "slight": "Very subtle natural room ambience that stays clean.",
                    "heavy": "Noticeable hall/room/KTV echo or reverb tail.",
                },
            },
            "harmony_risk": {
                "type": "choice",
                "instructions": "Check if backing vocals, harmony layers, or double-tracking overlap the lead voice in this clip.",
                "criteria": {
                    "none": "Clean single solo vocal line.",
                    "suspected": "Subtle shimmer or brief doubtful overlap.",
                    "obvious": "Clear harmony, octave doubling, or second voice audible.",
                },
            },
            "tight_or_tune": {
                "type": "choice",
                "instructions": "Check whether the singing sounds overly tight/pressed (strained chesty compression) OR exhibits electronic Auto-Tune / pitch-correction artifacts.",
                "criteria": {
                    "none": "Natural, relaxed breathing and smooth organic pitch transitions.",
                    "tight_vocal": "Noticeably squeezed, overly tight/chesty strained phonation.",
                    "autotune_or_ele": "Robotic, stepped pitch transitions or live Auto-Tune / electronic artifact.",
                },
            },
            "vocal_naturalness": {
                "type": "score",
                "instructions": "Rate overall suitability for natural breathable vocal training (higher = cleaner, more relaxed, natural timbre; penalize heavy reverb, harmonies, electronic tuning, or strained tight belts).",
                "criteria": [
                    "Unusable: heavy reverb, harmonies, BGM bleed, severe clipping, or obvious Auto-Tune artifacts.",
                    "Marginal: noticeably strained/tight throat compression, dull/noisy, or minor vocal blemishes.",
                    "Acceptable backup: clean solo singing, slightly flat or minor imperfections.",
                    "Ideal core vocal: dry, natural, relaxed, breathy solo timbre with zero artifacts.",
                ],
            },
            "clip_bucket": {
                "type": "choice",
                "instructions": "Select the best vocal dataset bucket considering is_above_high_cutoff and vocal quality. Use bucket_c only when is_above_high_cutoff is true and clean; use bucket_trash for reverb, harmony, bleed, robotic Auto-Tune, or overly tight strained voice.",
                "criteria": {
                    "bucket_a": "Core natural relaxed dry solo vocal (at or below high-pitch cutoff) ready for A_main.",
                    "bucket_b": "Decent acceptable solo vocal for secondary fallback B_standby.",
                    "bucket_c": "Clean natural high-pitch vocal above high-pitch cutoff without robotic Auto-Tune or tight squeeze (C_clean_high).",
                    "bucket_trash": "Eliminate due to reverb, harmony, BGM bleed, clipping, Auto-Tune artifacts, or strained tight throat (Trash).",
                },
            },
        }
        res = _invoke_gemini_decisions(
            cfg=cfg,
            context_text=json.dumps(clip_ctx, ensure_ascii=False),
            questions=questions,
            audio_bytes=audio_bytes,
            audio_mime=audio_mime,
            use_files_api=False,
            display_name=clip_path.name,
            audio_duration_sec=float(item_meta.get("duration_sec") or 4.0),
            cancel_check=cancel_check,
        )
        return _interpret_clip_decisions(
            answers=res.get("answers") or {},
            usage=res.get("usage") or {},
            f0_hz=f0,
            eff_high_f0_hz=eff_high_f0_hz,
            model_name=str(cfg.get("model") or "gemini-decision-2"),
        )

    prompt = (
        "你是一位资深人声数据集盲审助手。请结合实际听到的这段音频与下方声学参数，给出该切片的【参考归类建议】（最终决定权仍在人耳）。\n\n"
        f"切片信息：\n"
        f"- 文件：{item_meta.get('rel_path', clip_path.name)}（歌曲分组：{item_meta.get('song_group', '--')}）\n"
        f"- 时长：{item_meta.get('duration_sec', 0)}s | 中位基频：{f0} Hz ({note}) | 本数据集高音分流线：{eff_high_f0_hz:.1f} Hz\n"
        f"- 有效高频上限：{hf:.0f} Hz（注意：14~16kHz 直播歌回完全可收，禁止因为不是 20kHz 满带宽而淘汰！）\n"
        f"- 有效发声占比：{round(float(item_meta.get('active_vocal_ratio') or 0)*100, 1)}% | 连续削波帧：{item_meta.get('max_clip_run', 0)}"
        + (f" | 外部PC：{pc}" if pc is not None else "")
        + (f" | 立体声S/M：{sm}dB" if sm is not None else "")
        + (f" | 尾音衰减：{td}dB" if td is not None else "")
        + "\n\n"
        "核心挑选红线（极其重要）：\n"
        "1. **保留自然气感与松弛过渡**：不要把声带闭合过紧/用力挤卡的大实声当成优等品！气息自然、略微松弛的本音优先给 `A_主力`。\n"
        "2. **高音分流不误杀**：若基频高于高音分流线，但听起来自然不紧、无明显实时修音电音感，建议 `C_干净高音`；若明显电音/挤卡，建议 `Trash_淘汰`。\n"
        "3. **硬伤/污染果断淘汰 (`Trash_淘汰`)**：明显混响、和声/双声部重叠、伴奏泄露、破音/削波、电音味重、声带闭合过紧发实。\n"
        "4. 音色尚可但略平或微瑕的次优片段，建议 `B_备选`。\n\n"
        "请严格返回合法 JSON：\n"
        '{\n'
        '  "suggested_label": "A_主力" | "B_备选" | "C_干净高音" | "Trash_淘汰",\n'
        '  "reverb_risk": "none" | "slight" | "heavy",\n'
        '  "harmony_risk": "none" | "suspected" | "obvious",\n'
        '  "tight_or_tune_risk": "none" | "tight_vocal" | "autotune_or_ele",\n'
        '  "confidence": "high" | "medium" | "low",\n'
        '  "reason": "1~2句直观中文听感理由，说清音色自然度、是否有混响/和声/电音/太实"\n'
        "}"
    )

    raw_res = _invoke_multimodal_json(
        cfg=cfg,
        prompt_text=prompt,
        audio_bytes=audio_bytes,
        audio_mime=audio_mime,
        response_schema=_CLIP_SCHEMA,
        use_files_api=False,
        display_name=clip_path.name,
    )

    label = str(raw_res.get("suggested_label") or "B_备选")
    if label not in ("A_主力", "B_备选", "C_干净高音", "Trash_淘汰"):
        label = "B_备选"
    reverb_risk = str(raw_res.get("reverb_risk") or "none")
    if reverb_risk not in ("none", "slight", "heavy"):
        reverb_risk = "slight"
    harmony_risk = str(raw_res.get("harmony_risk") or "none")
    if harmony_risk not in ("none", "suspected", "obvious"):
        harmony_risk = "none"
    tune_risk = str(raw_res.get("tight_or_tune_risk") or "none")
    if tune_risk not in ("none", "tight_vocal", "autotune_or_ele"):
        tune_risk = "none"
    confidence = str(raw_res.get("confidence") or "medium")
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"

    return {
        "suggested_label": label,
        "reverb_risk": reverb_risk,
        "harmony_risk": harmony_risk,
        "tight_or_tune_risk": tune_risk,
        "confidence": confidence,
        "reason": str(raw_res.get("reason") or "").strip() or "已完成 AI 辅助评估",
        "model": cfg.get("model"),
        "analyzed_at": now_iso(),
    }
