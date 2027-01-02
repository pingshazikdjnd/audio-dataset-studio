"""Cross-platform launcher and PyInstaller entrypoint for Audio Dataset Studio."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import urllib.request


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _client_host(bind_host: str) -> str:
    h = (bind_host or "127.0.0.1").strip()
    if h in ("0.0.0.0", ""):
        return "127.0.0.1"
    if h == "::":
        return "::1"
    return h


def _format_url_host(host: str) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _is_port_listening(host: str, port: int) -> bool:
    target = _client_host(host)
    try:
        with socket.create_connection((target, port), timeout=0.4):
            return True
    except OSError:
        return False


def _http_get_no_proxy(url: str, timeout: float = 1.5) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as resp:
        return int(resp.status)


def _open_url(url: str) -> None:
    try:
        if os.name == "nt":
            os.startfile(url)
        else:
            import webbrowser

            webbrowser.open(url)
    except Exception:
        pass


def _wait_and_open_browser(url: str) -> None:
    for _ in range(120):
        time.sleep(0.25)
        try:
            if _http_get_no_proxy(f"{url}/api/tasks", timeout=1.0) == 200:
                _open_url(url)
                return
        except Exception:
            pass
    print(f"[提示] 未能自动拉起浏览器，请手动访问: {url}")


def _setup_frozen_file_logging(base_dir: "os.PathLike[str] | str") -> None:
    try:
        from pathlib import Path

        log_dir = Path(base_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "studio.log"
        if log_path.is_file() and log_path.stat().st_size > 2 * 1024 * 1024:
            bak = log_dir / "studio.1.log"
            try:
                log_path.replace(bak)
            except OSError:
                pass
        fh = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)

        class _Tee:
            def __init__(self, primary, secondary) -> None:
                self._p = primary
                self._s = secondary

            def write(self, data: str) -> int:
                try:
                    if self._p is not None:
                        self._p.write(data)
                except Exception:
                    pass
                try:
                    self._s.write(data)
                except Exception:
                    pass
                return len(data)

            def flush(self) -> None:
                for t in (self._p, self._s):
                    try:
                        if t is not None:
                            t.flush()
                    except Exception:
                        pass

            def isatty(self) -> bool:
                return bool(self._p is not None and getattr(self._p, "isatty", lambda: False)())

        sys.stdout = _Tee(sys.stdout, fh)  # type: ignore[assignment]
        sys.stderr = _Tee(sys.stderr, fh)  # type: ignore[assignment]
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] == "--pick-path":
        if len(raw_argv) < 2:
            sys.stderr.write("Missing pick-path JSON payload\n")
            return 2
        from path_picker import run_pick_path_cli

        return run_pick_path_cli(raw_argv[1])

    if raw_argv and raw_argv[0] == "--run-example-scorer":
        from scorers.example_scorer import main as scorer_main

        scorer_main()
        return 0

    raw_port = (os.environ.get("AUDIO_STUDIO_PORT") or os.environ.get("RVC_STUDIO_PORT") or "8000").strip()
    try:
        default_port = int(raw_port)
        if not (1 <= default_port <= 65535):
            default_port = 8000
    except ValueError:
        default_port = 8000

    parser = argparse.ArgumentParser(description="Audio Dataset Studio Launcher")
    parser.add_argument(
        "--host",
        default=(os.environ.get("AUDIO_STUDIO_HOST") or os.environ.get("RVC_STUDIO_HOST") or "127.0.0.1").strip(),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(raw_argv)

    if not (1 <= args.port <= 65535):
        print(f"[错误] 端口号非法 ({args.port})，请指定 1~65535 范围内的端口。")
        return 2

    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    client_host = _client_host(args.host)
    url = f"http://{_format_url_host(client_host)}:{args.port}"
    if _is_port_listening(args.host, args.port):
        try:
            if _http_get_no_proxy(f"{url}/api/tasks", timeout=2.0) == 200:
                print(f"[Audio Dataset Studio] 已在 {url} 运行，正在打开浏览器...")
                if not args.no_browser:
                    _open_url(url)
                return 0
        except Exception:
            pass
        print(f"[错误] 端口 {args.port} 已被其他程序占用，请用 --port 指定其他端口（如 --port 8001）。")
        return 1

    from storage import BASE_DIR, ensure_workspace_dirs, is_frozen

    ensure_workspace_dirs()
    if is_frozen():
        _setup_frozen_file_logging(BASE_DIR)

    import uvicorn
    from app import app

    if not args.no_browser:
        threading.Thread(
            target=_wait_and_open_browser,
            args=(url,),
            name="studio-browser-opener",
            daemon=True,
        ).start()

    print("=" * 64)
    print("  Audio Dataset Studio 已启动")
    print(f"  访问地址: {url}")
    print(f"  工作数据目录: {BASE_DIR}")
    print("  按 Ctrl + C 可安全停止服务")
    print("=" * 64)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info", use_colors=False)
    except OSError as exc:
        print(f"[错误] 服务绑定 {args.host}:{args.port} 失败: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
