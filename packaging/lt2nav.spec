# PyInstaller spec for the release builds:  pyinstaller packaging/lt2nav.spec
# macOS -> dist/LT2 Maze Nav.app      Windows / Linux -> dist/LT2MazeNav/ (folder with the LT2MazeNav executable)
import os
import sys
from pathlib import Path


ROOT = Path(SPECPATH).parent
VERSION = os.environ.get("LT2_VERSION", "0.0.0")
mac, win = sys.platform == "darwin", sys.platform == "win32"

datas = [
    (str(ROOT / "data" / "maze_parts.json"), "data"),
    (str(ROOT / "data" / "world_parts.json"), "data"),     # 3D model of Lumberland (camera tracking)
    (str(ROOT / "data" / "world_meta.json"), "data"),
    (str(ROOT / "data" / "world_ground.npz"), "data"),     # ground heights / water (road routing)
    (str(ROOT / "data" / "world_roads.npz"), "data"),      # road graph
    (str(ROOT / "data" / "world_places.json"), "data"),    # destinations (wiki interactive map markers)
    (str(ROOT / "data" / "worldmap.jpg"), "data"),         # HUD map (Lumber Tycoon 2 Wiki, CC BY-SA)
    (str(ROOT / "lt2nav" / "statsfont.npz"), "lt2nav"),       # glyphs for reading Roblox's debug stats panel
    (str(ROOT / "tests" / "data" / "stats_streaming_8px.npz"), "tests/data"),   # recorded stats panel for --selftest
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "packaging" / "THIRD_PARTY_NOTICES.md"), "."),
]
if mac:
    hidden = ["lt2nav.backends.mac", "lt2nav.overlay_app"]
    excludes = ["PySide6", "shiboken6", "lt2nav.qt_app", "lt2nav.backends.win", "lt2nav.backends.x11"]
elif win:
    hidden = ["lt2nav.backends.win", "lt2nav.qt_app", "windows_capture"]
    excludes = ["objc", "AppKit", "Quartz", "lt2nav.overlay_app", "lt2nav.backends.mac", "lt2nav.backends.x11"]
else:
    hidden = ["lt2nav.backends.x11", "lt2nav.qt_app", "Xlib.ext.xtest"]
    excludes = ["objc", "AppKit", "Quartz", "lt2nav.overlay_app", "lt2nav.backends.mac", "lt2nav.backends.win"]
# The app is numpy/SciPy only (image work in lt2nav/imgops.py): PyTorch, OpenCV & co. (tools only) must not sneak in.
excludes += ["torch", "torchvision", "sympy", "safetensors", "onnx", "onnxruntime", "PIL", "cv2", "tkinter", "matplotlib", "IPython", "pytest", "pandas"]
# (no SciPy subpackages excluded: scipy.signal, used to read the debug stats, imports interpolate / optimize / ...)

a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="LT2MazeNav",
    console=False,
    strip=False,                     # stripping breaks auditwheel-patched wheel libraries (SciPy's OpenBLAS)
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
