from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

AUTORESEARCH_DIR = Path(__file__).resolve().parent.parent
THIRD_PARTY_DIR = AUTORESEARCH_DIR / "third_party"
OPENEVOLVE_DIR = THIRD_PARTY_DIR / "openevolve"
NANOCHAT_DIR = THIRD_PARTY_DIR / "nanochat_vanilla"
NANOGPT_VISUAL_DIR = THIRD_PARTY_DIR / "nanoGPT_visual"
DSL_COMPILER_DIR = NANOGPT_VISUAL_DIR / "auto_design"
GPU_RUN_PATH = AUTORESEARCH_DIR / "gpu_run.py"

DEFAULT_PYTHON_BIN = os.environ.get("AUTORESEARCH_PYTHON_BIN") or sys.executable
DEFAULT_VLLM_BIN = os.environ.get("AUTORESEARCH_VLLM_BIN") or shutil.which("vllm") or "vllm"
DEFAULT_VLLM_MODEL = os.environ.get("AUTORESEARCH_VLLM_MODEL", "Qwen/Qwen3-Coder-30B-A3B-Instruct")
DEFAULT_SERVED_MODEL_NAME = os.environ.get("AUTORESEARCH_SERVED_MODEL_NAME", "Qwen3-Coder-30B-A3B-Instruct")


def ensure_sys_path(*paths: str | Path) -> None:
    for path in reversed(paths):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
