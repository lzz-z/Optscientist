"""Compatibility wrapper for watchdogs.watchdog_nanochat_top10."""

from watchdogs.watchdog_nanochat_top10 import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "watchdogs" / "watchdog_nanochat_top10.py"), run_name="__main__")
