"""Compatibility wrapper for trainers.train_baseline."""

from trainers.train_baseline import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "trainers" / "train_baseline.py"), run_name="__main__")
