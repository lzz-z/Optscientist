"""Compatibility wrapper for trainers.train_dsl."""

from trainers.train_dsl import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "trainers" / "train_dsl.py"), run_name="__main__")
