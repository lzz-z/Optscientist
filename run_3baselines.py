"""Compatibility wrapper for runners.run_3baselines."""

from runners.run_3baselines import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "runners" / "run_3baselines.py"), run_name="__main__")
