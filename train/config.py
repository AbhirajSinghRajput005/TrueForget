"""Defaults for the single-GPU Kaggle workflow."""

import os
from pathlib import Path

DEFAULT_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
FALLBACK_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_ID = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
MODEL_REVISION = os.environ.get("MODEL_REVISION", "main")
SMOKE_MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
WORK_DIR = Path(os.environ.get("TRUEFORGET_WORK_DIR", "/kaggle/working"))
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEED = 42
