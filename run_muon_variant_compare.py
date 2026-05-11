"""Compatibility wrapper for runners.run_muon_variant_compare."""

from runners.run_muon_variant_compare import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "runners" / "run_muon_variant_compare.py"), run_name="__main__")
