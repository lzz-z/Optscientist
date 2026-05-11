"""Compatibility wrapper for watchdogs.watchdog_openevolve_api."""

from watchdogs.watchdog_openevolve_api import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "watchdogs" / "watchdog_openevolve_api.py"), run_name="__main__")
