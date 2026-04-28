# Unsloth Bonus Guide (Linux + CUDA)

Unsloth is a drop-in accelerator for HF+TRL+QLoRA on NVIDIA GPUs. Use it if you have
a Linux box with a recent CUDA GPU and want roughly 2× faster ablation runs.

---

## When to use Unsloth

- You're on **Linux + CUDA** (RTX 3060 / 4090 / A100 / H100, etc.).
- You want **~2× speedup** and **~30% lower VRAM** vs HF+TRL+QLoRA.
- You're scaling beyond Qwen2.5-0.5B (1.5B / 3B / 7B fits cleanly with Unsloth).
- The HW6 ablation matrix (3 variants) is taking > 45 minutes on your hardware.

## When NOT to use it

- **Mac (any chip)** — no CUDA, no Unsloth. Stick with MLX (Path A).
- **CPU-only** — Unsloth requires CUDA kernels.
- You're already happy with HF+TRL run times. Don't add a dependency for a 30-second win.
- You depend on bleeding-edge `transformers` / `trl` features — Unsloth pins versions.

## Install

```bash
pip install unsloth
# That's it. Unsloth handles its own torch / xformers / triton wheels.
```

## Drop-in replacement for SFTRunner

```python
from unsloth import FastLanguageModel
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    max_seq_length=512,
    load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.0,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=ds,
    args=SFTConfig(max_steps=30, per_device_train_batch_size=2, output_dir="out/"),
)
trainer.train()
```

## Speed comparison (rough, RTX 4090, Qwen2.5-0.5B, 30 steps)

| Backend                    | Time   | Peak VRAM |
|----------------------------|--------|-----------|
| HF + TRL + QLoRA (default) | ~6 min | ~5.2 GB   |
| Unsloth + QLoRA            | ~3 min | ~3.8 GB   |

## Caveats

- **CUDA-only.** No CPU / Mac / ROCm support today.
- **Version pinning** — Unsloth pins `transformers` and `trl`; if you've already pinned
  `peft==0.14.0` and `trl==0.13.0` for HW5/6, double-check the resolved set after install.
- **DoRA / PiSSA** support is gated behind extra config flags; the simple LoRA path
  above just works. If your `LoraConfig` uses `use_dora=True`, see Unsloth's docs.
- **Logging** — Unsloth prints its own progress; set `report_to="none"` in SFTConfig
  if you want the AblationRunner's own logger to stay clean.
