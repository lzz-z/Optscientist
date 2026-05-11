"""Compatibility wrapper for trainers.train_nanochat_d21_dsl_native."""

from trainers.train_nanochat_d21_dsl_native import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "trainers" / "train_nanochat_d21_dsl_native.py"), run_name="__main__")
