"""Lightweight stdlib-only native folder/file picker for Audio Dataset Studio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any


def pick_path_via_osascript(cfg: dict[str, Any]) -> str:
    mode = "file" if cfg.get("mode") == "file" else "directory"
    file_kind = cfg.get("file_kind") or "all"
    title = str(cfg.get("title") or ("选择文件夹" if mode == "directory" else "选择文件"))
    init_dir = str(cfg.get("initial_dir") or "").strip()
    if init_dir:
        if os.path.isfile(init_dir):
            init_dir = os.path.dirname(init_dir)
        if not os.path.isdir(init_dir):
            init_dir = ""

    ext_map = {
        "csv": ["csv"],
        "wav": ["wav"],
        "image": ["png", "jpg", "jpeg", "webp", "bmp"],
        "json": ["json"],
    }
    exts = ext_map.get(file_kind, [])

    lines = ["on run argv"]
    lines.append("  set dlgTitle to item 1 of argv")
    lines.append("  set initDir to item 2 of argv")
    lines.append("  try")
    if mode == "directory":
        lines.append('    if initDir is not "" then')
        lines.append("      set chosen to choose folder with prompt dlgTitle default location (POSIX file initDir)")
        lines.append("    else")
        lines.append("      set chosen to choose folder with prompt dlgTitle")
        lines.append("    end if")
    else:
        type_clause = ""
        if exts:
            quoted = ", ".join(f'"{e}"' for e in exts)
            type_clause = f" of type {{{quoted}}}"
        lines.append('    if initDir is not "" then')
        lines.append(
            f"      set chosen to choose file with prompt dlgTitle{type_clause} default location (POSIX file initDir)"
        )
        lines.append("    else")
        lines.append(f"      set chosen to choose file with prompt dlgTitle{type_clause}")
        lines.append("    end if")
    lines.append("    return POSIX path of chosen")
    lines.append("  on error number -128")
    lines.append('    return ""')
    lines.append("  end try")
    lines.append("end run")

    res = subprocess.run(
        ["osascript", "-e", "\n".join(lines), title, init_dir],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "osascript failed").strip())
    return (res.stdout or "").strip()


def pick_path_via_tkinter(cfg: dict[str, Any]) -> str:
    import ctypes
    import tkinter as tk
    from tkinter import filedialog

    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()

    init_dir = str(cfg.get("initial_dir") or "").strip()
    if init_dir:
        if os.path.isfile(init_dir):
            init_dir = os.path.dirname(init_dir)
        if not os.path.isdir(init_dir):
            init_dir = ""

    mode = "file" if cfg.get("mode") == "file" else "directory"
    title = str(cfg.get("title") or ("选择文件夹" if mode == "directory" else "选择文件"))
    if mode == "directory":
        chosen = filedialog.askdirectory(
            parent=root,
            title=title,
            initialdir=init_dir or None,
            mustexist=True,
        )
    else:
        fk = str(cfg.get("file_kind") or "all")
        if fk == "csv":
            fts = [("CSV 文件", "*.csv"), ("所有文件", "*.*")]
        elif fk == "wav":
            fts = [("WAV 音频文件", "*.wav"), ("所有文件", "*.*")]
        elif fk == "image":
            fts = [("图片文件", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("所有文件", "*.*")]
        elif fk == "json":
            fts = [("JSON 文件", "*.json"), ("所有文件", "*.*")]
        else:
            fts = [("所有文件", "*.*")]
        chosen = filedialog.askopenfilename(
            parent=root,
            title=title,
            initialdir=init_dir or None,
            filetypes=fts,
        )
    root.destroy()
    if chosen:
        chosen = os.path.normpath(chosen)
    return chosen or ""


def run_pick_path_cli(payload_json: str) -> int:
    cfg = json.loads(payload_json)
    if sys.platform == "darwin":
        chosen = pick_path_via_osascript(cfg)
    else:
        chosen = pick_path_via_tkinter(cfg)
    print(json.dumps({"path": chosen or ""}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print(json.dumps({"path": "", "error": "missing payload argument"}, ensure_ascii=False))
        raise SystemExit(2)
    raise SystemExit(run_pick_path_cli(sys.argv[1]))
