"""Compatibility wrapper for watchdogs.watchdog."""

from watchdogs.watchdog import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "watchdogs" / "watchdog.py"), run_name="__main__")
