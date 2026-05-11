"""Compatibility wrapper for runners.dsl_baseline_worker."""

from runners.dsl_baseline_worker import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "runners" / "dsl_baseline_worker.py"), run_name="__main__")
