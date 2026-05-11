"""Compatibility wrapper for analysis.plot_opt_state_pareto."""

from analysis.plot_opt_state_pareto import *  # noqa: F401,F403

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(str(Path(__file__).resolve().parent / "analysis" / "plot_opt_state_pareto.py"), run_name="__main__")
