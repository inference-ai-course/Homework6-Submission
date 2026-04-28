"""Configuration for Week 6 notebooks (SFT Part II — Data Quality, Diversity, Elo)"""

import os
import platform
from pathlib import Path

# Project roots (config.py lives at Homework6-Submission/src/config.py)
_HW6_ROOT = Path(__file__).resolve().parent.parent          # .../Homework6-Submission
_REPO_ROOT = _HW6_ROOT.parent                               # .../inferenceAI
_HW5_ROOT  = _REPO_ROOT / "Homework5-Submission"

# Selected path: "A" = MLX (Mac Apple Silicon), "B" = HF+TRL (GPU/CPU), "C" = Cloud GPU
PATH = "A"

# Default LLM models for inference and judge calls
CLAUDE_MODEL        = "claude-sonnet-4-6"
CLAUDE_HAIKU_MODEL  = "claude-haiku-4-5-20251001"
OLLAMA_MODEL        = "qwen3.5:27b"

# Optional OpenAI for the bonus battle in NB07 (gracefully skipped without key)
OPENAI_MODEL          = "gpt-4o-mini"
OPENAI_FALLBACK_MODEL = "gpt-3.5-turbo"
OPENAI_AVAILABLE      = bool(os.environ.get("OPENAI_API_KEY"))

# Base model for fine-tuning (HuggingFace Hub ID) — same as HW5 for continuity
BASE_MODEL_HF  = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL_MLX = "mlx-community/Qwen2.5-0.5B-Instruct-bf16"

# Where HW5's adapter lives (consumed by NB01 + NB05 + NB06)
# Use absolute paths anchored to this file so they work regardless of notebook cwd
HW5_ADAPTER_PATH = str(_HW5_ROOT / "outputs" / "sft_adapter")
HW5_DATASET_PATH = str(_HW5_ROOT / "outputs" / "synthetic_dataset.jsonl")

# Auto-detect fine-tuning backend unless overridden by env var
def _detect_backend() -> str:
    override = os.environ.get("FINETUNE_BACKEND", "").lower()
    if override in ("mlx", "hf"):
        return override
    is_apple = (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
    )
    if is_apple:
        try:
            import mlx  # noqa: F401
            return "mlx"
        except ImportError:
            pass
    return "hf"

FINETUNE_BACKEND = _detect_backend()
