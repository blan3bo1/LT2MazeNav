"""Where things live.

RES   read-only resources (data/, bundled models). In a source checkout this is the project folder; in a packaged
      build (PyInstaller) it is the bundle's resource folder, which must not be written to.
USER  writable per-user folder: nav-graph cache, downloaded models, the selected-model file, debug logs.
      Source checkout: the project folder (as before). Packaged build:
        macOS    ~/Library/Application Support/LT2 Maze Nav
        Windows  %LOCALAPPDATA%\\LT2 Maze Nav
        Linux    $XDG_DATA_HOME/lt2-maze-nav  (default ~/.local/share/lt2-maze-nav)
      LT2_USER_DIR overrides it (used by tests).
"""
import os
import sys
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
SRC = Path(__file__).resolve().parent.parent
RES = Path(getattr(sys, "_MEIPASS", SRC)) if FROZEN else SRC


def _user_dir():
    env = os.environ.get("LT2_USER_DIR")
    if env:
        return Path(env).expanduser()
    if not FROZEN:
        return SRC
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LT2 Maze Nav"
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "LT2 Maze Nav"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "lt2-maze-nav"


USER = _user_dir()
CACHE = USER / "data" / "cache"
LOGS = USER / "logs"
USER_MODELS = USER / "models"


def model_search_dirs():
    """Downloaded models first, then any shipped with the build / checkout."""
    out = [USER_MODELS]
    if RES / "models" != USER_MODELS:
        out.append(RES / "models")
    return out
