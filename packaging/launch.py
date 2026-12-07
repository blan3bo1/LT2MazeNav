"""PyInstaller entry point.

Windowed builds have no console (sys.stdout is None), so output and crash traces go to
<user folder>/logs/lt2nav.log instead (overwritten each launch; it stays on this computer).
"""
import multiprocessing
import sys


def _log_to_file():
    from lt2nav.paths import LOGS
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        f = open(LOGS / "lt2nav.log", "w", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = f
    except OSError:
        pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.stdout is None or sys.stderr is None:
        _log_to_file()
    from lt2nav.__main__ import main
    sys.exit(main())
