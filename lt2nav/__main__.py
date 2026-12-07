"""python -m lt2nav  ->  the overlay for this OS (Cocoa on macOS, Qt on Windows / Linux).
python -m lt2nav --selftest  ->  smoke test (used on every packaged build)."""
import os
import sys


def main():
    if "--selftest" in sys.argv:
        from .selftest import run
        return run()
    if sys.platform == "darwin" and os.environ.get("LT2_UI") != "qt":
        from .overlay_app import main as run
    else:
        from .qt_app import main as run
    return run()


if __name__ == "__main__":
    sys.exit(main())
