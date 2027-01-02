# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, copy_metadata

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent
APP_VERSION = os.environ.get("AUDIO_STUDIO_APP_VERSION", "1.0.0").strip()

datas = [
    (str(REPO_ROOT / "static"), "static"),
    (str(REPO_ROOT / "scorers"), "scorers"),
    (str(REPO_ROOT / "pyproject.toml"), "."),
    (str(REPO_ROOT / "LICENSE"), "."),
]
binaries = []
hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "tkinter",
    "tkinter.filedialog",
    "app",
    "storage",
    "audio_analyzer",
    "ai_advisor",
    "dataset_packer",
    "exporter",
    "external_scorer",
    "path_picker",
    "scorers.example_scorer",
    "scipy._lib.messagestream",
]

for pkg in ("soundfile", "parselmouth", "pyloudnorm"):
    tmp = collect_all(pkg)
    datas += tmp[0]
    binaries += tmp[1]
    hiddenimports += tmp[2]

for dist_name in (
    "numpy",
    "scipy",
    "soundfile",
    "praat-parselmouth",
    "pyloudnorm",
    "fastapi",
    "uvicorn",
):
    datas += copy_metadata(dist_name)

a = Analysis(
    [str(REPO_ROOT / "launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="audio-dataset-studio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="audio-dataset-studio",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Audio Dataset Studio.app",
        icon=None,
        bundle_identifier="com.pingshazikdjnd.audiodatasetstudio",
        info_plist={
            "CFBundleName": "Audio Dataset Studio",
            "CFBundleDisplayName": "Audio Dataset Studio",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
        },
    )
