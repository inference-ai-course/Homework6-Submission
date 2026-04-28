"""Week 6: Data-mixture ablation runner — train multiple SFT variants and compare via judge."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Data mixture builder
# ---------------------------------------------------------------------------

def make_data_mixtures(
    hw5_data: list[dict],
    hw6_data: list[dict],
    ratios: Optional[list[tuple[float, float]]] = None,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Build named mixtures from HW5 and HW6 datasets at the requested (h5, h6) ratios."""
    if ratios is None:
        ratios = [(1.0, 0.0), (0.0, 1.0), (0.5, 0.5)]

    rng = random.Random(seed)
    n_total = max(len(hw5_data), len(hw6_data))
    print(
        f"[ablation_runner] make_data_mixtures: hw5={len(hw5_data)}, hw6={len(hw6_data)}, "
        f"target_N={n_total}, ratios={ratios}"
    )

    mixtures: dict[str, list[dict]] = {}

    for h5_ratio, h6_ratio in ratios:
        n_from_h5 = math.floor(n_total * h5_ratio)
        n_from_h6 = math.floor(n_total * h6_ratio)

        # Sample (with replacement only if requested count exceeds source size)
        h5_sample: list[dict] = []
        if n_from_h5 > 0 and len(hw5_data) > 0:
            if n_from_h5 <= len(hw5_data):
                h5_sample = rng.sample(hw5_data, n_from_h5)
            else:
                h5_sample = [rng.choice(hw5_data) for _ in range(n_from_h5)]

        h6_sample: list[dict] = []
        if n_from_h6 > 0 and len(hw6_data) > 0:
            if n_from_h6 <= len(hw6_data):
                h6_sample = rng.sample(hw6_data, n_from_h6)
            else:
                h6_sample = [rng.choice(hw6_data) for _ in range(n_from_h6)]

        combined = h5_sample + h6_sample
        rng.shuffle(combined)

        # Naming
        if h5_ratio == 1.0 and h6_ratio == 0.0:
            name = "hw5_only"
        elif h5_ratio == 0.0 and h6_ratio == 1.0:
            name = "hw6_only"
        elif abs(h5_ratio - 0.5) < 1e-9 and abs(h6_ratio - 0.5) < 1e-9:
            name = "mix_50_50"
        else:
            name = f"mix_{int(round(h5_ratio * 100))}_{int(round(h6_ratio * 100))}"

        mixtures[name] = combined
        print(
            f"[ablation_runner] Mixture '{name}': "
            f"{len(h5_sample)} from hw5 + {len(h6_sample)} from hw6 = {len(combined)} total"
        )

    return mixtures


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------

class AblationRunner:
    """Train multiple SFT variants on different data mixtures with shared hyperparams."""

    def __init__(
        self,
        backend: str = "mlx",
        base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        max_steps: int = 30,
        learning_rate: float = 1e-4,
        per_device_batch_size: int = 2,
        lora_rank: int = 8,
        max_seq_length: int = 512,
        use_4bit: bool = True,
    ):
        """Initialize ablation runner with shared hyperparams across all variants."""
        self.backend = backend
        self.base_model = base_model
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.per_device_batch_size = per_device_batch_size
        self.lora_rank = lora_rank
        self.max_seq_length = max_seq_length
        self.use_4bit = use_4bit
        print(
            f"[ablation_runner] AblationRunner initialized: "
            f"backend={backend}, base_model={base_model}, max_steps={max_steps}, "
            f"lr={learning_rate}, batch={per_device_batch_size}, rank={lora_rank}"
        )

    def train_variant(
        self,
        variant_name: str,
        dataset: Any,
        output_dir: str,
    ) -> dict:
        """Train one variant; returns {variant, train_loss, steps, adapter_path}."""
        try:
            from .sft_trainer import SFTRunner  # type: ignore
        except ImportError:
            from sft_trainer import SFTRunner  # type: ignore

        try:
            from .lora_setup import build_lora_config  # type: ignore
        except ImportError:
            from lora_setup import build_lora_config  # type: ignore

        print(
            f"[ablation_runner] Training variant '{variant_name}' "
            f"({len(dataset) if hasattr(dataset, '__len__') else '?'} examples) -> {output_dir}"
        )

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        try:
            # alpha=lora_rank keeps MLX scale=rank (scale=alpha/rank*rank=alpha), avoids collapse
            lora_cfg = build_lora_config(rank=self.lora_rank, alpha=self.lora_rank, variant="vanilla")
        except Exception as e:
            # MLX backend doesn't strictly need a peft LoraConfig object.
            print(f"[ablation_runner] build_lora_config skipped: {e}")
            lora_cfg = None

        runner = SFTRunner(backend=self.backend, base_model=self.base_model)

        result = runner.train(
            dataset=dataset,
            lora_config=lora_cfg,
            output_dir=output_dir,
            max_steps=self.max_steps,
            learning_rate=self.learning_rate,
            per_device_batch_size=self.per_device_batch_size,
            max_seq_length=self.max_seq_length,
            use_4bit=self.use_4bit,
        )

        variant_result = {
            "variant": variant_name,
            "train_loss": float(result.get("train_loss", float("nan"))),
            "steps": int(result.get("steps", 0)),
            "adapter_path": str(result.get("adapter_path", output_dir)),
        }
        print(
            f"[ablation_runner] Variant '{variant_name}' done: "
            f"loss={variant_result['train_loss']:.4f}, steps={variant_result['steps']}"
        )
        return variant_result

    def train_all(
        self,
        variants: dict[str, list[dict]],
        output_root: str = "outputs/ablation",
    ) -> dict:
        """Train all variants under output_root/<variant_name>/; returns {variant: result}."""
        Path(output_root).mkdir(parents=True, exist_ok=True)
        print(f"[ablation_runner] train_all: {len(variants)} variants -> {output_root}")

        all_results: dict[str, dict] = {}
        for i, (name, dataset) in enumerate(variants.items()):
            print(f"[ablation_runner] === Variant {i + 1}/{len(variants)}: '{name}' ===")
            variant_dir = str(Path(output_root) / name)
            try:
                all_results[name] = self.train_variant(name, dataset, variant_dir)
            except Exception as e:
                print(f"[ablation_runner] Variant '{name}' FAILED: {e}")
                all_results[name] = {
                    "variant": name,
                    "train_loss": float("nan"),
                    "steps": 0,
                    "adapter_path": variant_dir,
                    "error": str(e),
                }
        return all_results


# ---------------------------------------------------------------------------
# Variant comparison via judge
# ---------------------------------------------------------------------------

def compare_variants(
    variant_results: dict,
    judge_set: list[dict],
    judge_client: Any,
    rubric: Optional[str] = None,
    max_eval_per_variant: int = 5,
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    backend: str = "hf",
    max_new_tokens: int = 200,
) -> dict:
    """Build a model_fn from each variant's adapter and run judge_llm_eval to compare."""
    if rubric is None:
        rubric = (
            "1 = wrong / nonsensical. "
            "2 = poorly answered. "
            "3 = partially correct, missing key details. "
            "4 = correct and helpful with minor flaws. "
            "5 = excellent: accurate, specific, well-structured."
        )

    try:
        from .model_eval import judge_llm_eval  # type: ignore
    except ImportError:
        from model_eval import judge_llm_eval  # type: ignore

    try:
        from .real_models import make_inference_fn_from_adapter  # type: ignore
    except ImportError:
        from real_models import make_inference_fn_from_adapter  # type: ignore

    eval_set = judge_set[:max_eval_per_variant]
    print(
        f"[ablation_runner] compare_variants: {len(variant_results)} variants on "
        f"{len(eval_set)} judge items (backend={backend})"
    )

    comparison: dict[str, dict] = {}

    for name, result in variant_results.items():
        adapter_path = result.get("adapter_path")
        train_loss = float(result.get("train_loss", float("nan")))

        if not adapter_path or "error" in result:
            print(f"[ablation_runner] Skipping '{name}' (no adapter or training error)")
            comparison[name] = {
                "train_loss": train_loss,
                "judge_mean_score": float("nan"),
                "judge_pass_rate": float("nan"),
                "samples": [],
                "error": result.get("error", "no adapter_path"),
            }
            continue

        print(f"[ablation_runner] Building inference fn for '{name}' from {adapter_path}")
        try:
            model_fn = make_inference_fn_from_adapter(
                adapter_path=adapter_path,
                base_model=base_model,
                backend=backend,
                max_new_tokens=max_new_tokens,
            )
        except Exception as e:
            print(f"[ablation_runner] make_inference_fn_from_adapter failed for '{name}': {e}")
            comparison[name] = {
                "train_loss": train_loss,
                "judge_mean_score": float("nan"),
                "judge_pass_rate": float("nan"),
                "samples": [],
                "error": f"adapter load failed: {e}",
            }
            continue

        print(f"[ablation_runner] Running judge_llm_eval for '{name}'...")
        try:
            judge_result = judge_llm_eval(
                model_fn=model_fn,
                test_set=eval_set,
                rubric=rubric,
                judge_client=judge_client,
            )
        except Exception as e:
            print(f"[ablation_runner] judge_llm_eval failed for '{name}': {e}")
            comparison[name] = {
                "train_loss": train_loss,
                "judge_mean_score": float("nan"),
                "judge_pass_rate": float("nan"),
                "samples": [],
                "error": f"judge eval failed: {e}",
            }
            continue

        comparison[name] = {
            "train_loss": train_loss,
            "judge_mean_score": float(judge_result.get("mean", 0.0)),
            "judge_pass_rate": float(judge_result.get("pass_rate", 0.0)),
            "samples": judge_result.get("details", []),
        }
        print(
            f"[ablation_runner] '{name}': train_loss={train_loss:.4f}, "
            f"judge_mean={comparison[name]['judge_mean_score']:.2f}, "
            f"pass_rate={comparison[name]['judge_pass_rate']:.1%}"
        )

    return comparison


def save_ablation_scoreboard(comparison: dict, path: str) -> None:
    """Save comparison dict to JSON, creating parent dirs."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2, default=str)
    print(f"[ablation_runner] Ablation scoreboard saved to {out_path}")
