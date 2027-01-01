"""Cross-platform launcher and PyInstaller entrypoint for Audio Dataset Studio."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import urllib.request


def _is_port_listening(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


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
    for _ in range(60):
        time.sleep(0.25)
        try:
            with urllib.request.urlopen(f"{url}/api/tasks", timeout=1.0) as resp:
                if resp.status == 200:
                    _open_url(url)
                    return
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] == "--pick-path":
        if len(raw_argv) < 2:
            sys.stderr.write("Missing pick-path JSON payload\n")
            return 2
        from path_picker import run_pick_path_cli

        return run_pick_path_cli(raw_argv[1])

    parser = argparse.ArgumentParser(description="Audio Dataset Studio Launcher")
    parser.add_argument(
        "--host",
        default=os.environ.get("AUDIO_STUDIO_HOST") or os.environ.get("RVC_STUDIO_HOST", "127.0.0.1"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("AUDIO_STUDIO_PORT") or os.environ.get("RVC_STUDIO_PORT", "8000")),
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(raw_argv)

    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    url = f"http://{args.host}:{args.port}"
    if _is_port_listening(args.host, args.port):
        try:
            with urllib.request.urlopen(f"{url}/api/tasks", timeout=2.0) as resp:
                if resp.status == 200:
                    print(f"[Audio Dataset Studio] 已在 {url} 运行，正在打开浏览器...")
                    if not args.no_browser:
                        _open_url(url)
                    return 0
        except Exception:
            print(f"[错误] 端口 {args.port} 已被其他程序占用，请用 --port 指定其他端口（如 --port 8001）。")
            return 1

    import uvicorn
    from app import app
    from storage import BASE_DIR, ensure_workspace_dirs

    ensure_workspace_dirs()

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
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", use_colors=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
