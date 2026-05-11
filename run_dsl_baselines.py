"""Compatibility wrapper for runners.run_dsl_baselines."""

from runners.run_dsl_baselines import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "runners" / "run_dsl_baselines.py"), run_name="__main__")
