# PyInstaller spec for the release builds:  pyinstaller packaging/lt2nav.spec
# macOS -> dist/LT2 Maze Nav.app      Windows / Linux -> dist/LT2MazeNav/ (folder with the LT2MazeNav executable)
# The pose network is not bundled: the app downloads it on first launch and verifies its SHA-256.
import os
import sys
from pathlib import Path

import importlib.util

ROOT = Path(SPECPATH).parent
VERSION = os.environ.get("LT2_VERSION", "0.0.0")
mac, win = sys.platform == "darwin", sys.platform == "win32"

datas = [
    (str(ROOT / "data" / "maze_parts.json"), "data"),
    (str(ROOT / "data" / "cells.npz"), "data"),
    (str(ROOT / "data" / "floormap.npz"), "data"),
    (str(ROOT / "models" / "motion.npz"), "models"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "packaging" / "THIRD_PARTY_NOTICES.md"), "."),
]
if mac:
    hidden = ["lt2nav.backends.mac", "lt2nav.overlay_app"]
    excludes = ["PySide6", "shiboken6", "lt2nav.qt_app", "lt2nav.backends.win", "lt2nav.backends.x11"]
elif win:
    hidden = ["lt2nav.backends.win", "lt2nav.qt_app"]
    excludes = ["objc", "AppKit", "Quartz", "lt2nav.overlay_app", "lt2nav.backends.mac", "lt2nav.backends.x11"]
else:
    hidden = ["lt2nav.backends.x11", "lt2nav.qt_app", "Xlib.ext.xtest"]
    excludes = ["objc", "AppKit", "Quartz", "lt2nav.overlay_app", "lt2nav.backends.mac", "lt2nav.backends.win"]
# training / dev-only modules and heavy optional packages
excludes += ["lt2nav.dataset", "lt2nav.sampling", "lt2nav.vo", "lt2nav.align", "tkinter", "matplotlib", "IPython",
             "pytest", "pandas", "torch.utils.tensorboard", "tensorboard"]

# torchvision's compiled operators (_C_stable.so / .pyd in recent versions) and their bundled libraries aren't picked
# up by the stock hook: copy them next to the package exactly as they are installed.
TV = Path(importlib.util.find_spec("torchvision").origin).parent
binaries = [(str(f), "torchvision") for f in TV.iterdir() if f.suffix in (".so", ".pyd", ".dll", ".dylib")]
for sub in (".dylibs", "lib"):
    if (TV / sub).is_dir():
        binaries += [(str(f), f"torchvision/{sub}") for f in (TV / sub).iterdir() if f.is_file()]
for libdir in ("torchvision.libs",):            # Linux wheels keep extra .so files beside the package
    if (TV.parent / libdir).is_dir():
        binaries += [(str(f), libdir) for f in (TV.parent / libdir).iterdir() if f.is_file()]

a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
    module_collection_mode={"torch": "pyz+py", "torchvision": "pyz+py"},   # torch reads some of its own sources
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="LT2MazeNav",
    console=False,
    strip=False,
    upx=False,
    target_arch=None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="LT2MazeNav")
if mac:
    app = BUNDLE(
        coll,
        name="LT2 Maze Nav.app",
        bundle_identifier="io.github.lt2wiki.lt2mazenav",
        version=VERSION,
        info_plist={
            "LSUIElement": True,                      # menu-bar app: no Dock icon
            "CFBundleShortVersionString": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.3",          # ScreenCaptureKit
        },
    )
