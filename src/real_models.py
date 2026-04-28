"""Week 6: Unified inference client across Claude, OpenAI, Ollama, and local fine-tuned adapters."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Unified real-model client
# ---------------------------------------------------------------------------

class RealModelClient:
    """Unified inference for Claude, OpenAI (optional), Ollama, and local fine-tuned adapters."""

    SUPPORTED_MODELS: dict[str, dict[str, str]] = {
        "claude-haiku-4-5":  {"provider": "claude", "model_id": "claude-haiku-4-5-20251001"},
        "claude-sonnet-4-6": {"provider": "claude", "model_id": "claude-sonnet-4-6"},
        "gpt-4o-mini":       {"provider": "openai", "model_id": "gpt-4o-mini"},
        "gpt-3.5-turbo":     {"provider": "openai", "model_id": "gpt-3.5-turbo"},
        "qwen3.5:27b":       {"provider": "ollama", "model_id": "qwen3.5:27b"},
    }

    def __init__(self, llm_client: Any = None):
        """Initialize with optional LLMClient (Claude/Ollama); lazy-init OpenAI; register locals."""
        self._llm = llm_client
        self._openai_client: Any = None
        self._local_models: dict[str, Callable[[str], str]] = {}
        self._available_models: list[str] = []

        self._init_openai()
        self._populate_available()

        print(
            f"[real_models] RealModelClient ready. "
            f"Available models: {self._available_models}"
        )

    # ------------------------------------------------------------------
    # Init helpers
    # ------------------------------------------------------------------

    def _init_openai(self) -> None:
        """Lazy-import openai; if no API key or import fails, leave _openai_client None."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("[real_models] OPENAI_API_KEY not set; OpenAI models will be skipped.")
            self._openai_client = None
            return
        try:
            from openai import OpenAI  # lazy import
        except ImportError:
            print("[real_models] 'openai' package not installed; OpenAI models will be skipped.")
            self._openai_client = None
            return
        try:
            self._openai_client = OpenAI(api_key=api_key)
            print("[real_models] OpenAI client initialized.")
        except Exception as e:
            print(f"[real_models] OpenAI init failed: {e}; OpenAI models will be skipped.")
            self._openai_client = None

    def _populate_available(self) -> None:
        """Determine which SUPPORTED_MODELS are reachable in the current environment."""
        self._available_models = []
        llm_path = getattr(self._llm, "path", None) if self._llm is not None else None

        for name, spec in self.SUPPORTED_MODELS.items():
            provider = spec["provider"]
            if provider == "claude" and llm_path in ("A", "C"):
                self._available_models.append(name)
            elif provider == "ollama" and llm_path in ("B", "C"):
                self._available_models.append(name)
            elif provider == "openai" and self._openai_client is not None:
                self._available_models.append(name)

        # Local models registered later are appended when register_local_model is called.

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_available(self, model: str) -> bool:
        """Return True if a model name is callable in this environment."""
        return model in self._available_models or model in self._local_models

    def available_models(self) -> list[str]:
        """List of model names that can be called (built-in + registered local)."""
        return list(self._available_models) + list(self._local_models.keys())

    def generate(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 200,
        system: Optional[str] = None,
    ) -> str:
        """Generate from the named model; returns text or '[skipped: ...]' if unavailable."""
        if model in self._local_models:
            try:
                return str(self._local_models[model](prompt))
            except Exception as e:
                print(f"[real_models] Local model '{model}' failed: {e}")
                return f"[skipped: {model} error: {e}]"

        if model not in self.SUPPORTED_MODELS:
            print(f"[real_models] Unknown model '{model}'.")
            return f"[skipped: {model} unknown]"

        spec = self.SUPPORTED_MODELS[model]
        provider = spec["provider"]
        model_id = spec["model_id"]

        if provider == "claude":
            return self._generate_claude(prompt, model_id, max_tokens, system)
        if provider == "openai":
            return self._generate_openai(prompt, model_id, max_tokens, system)
        if provider == "ollama":
            return self._generate_ollama(prompt, model_id, max_tokens, system)

        return f"[skipped: {model} unsupported provider]"

    def batch_generate(
        self,
        prompts: list[str],
        models: list[str],
    ) -> dict[str, dict[str, str]]:
        """Return {prompt: {model: response_text}}; skip unavailable models with a warning."""
        print(
            f"[real_models] batch_generate: {len(prompts)} prompts x {len(models)} models"
        )
        out: dict[str, dict[str, str]] = {}
        for p_idx, prompt in enumerate(prompts):
            out[prompt] = {}
            for m in models:
                if not self.is_available(m):
                    print(
                        f"[real_models] Skipping unavailable model '{m}' "
                        f"(prompt {p_idx + 1}/{len(prompts)})"
                    )
                    out[prompt][m] = f"[skipped: {m} unavailable]"
                    continue
                print(
                    f"[real_models] Generating: prompt {p_idx + 1}/{len(prompts)}, model='{m}'"
                )
                out[prompt][m] = self.generate(prompt, model=m)
        return out

    def register_local_model(self, name: str, model_fn: Callable[[str], str]) -> None:
        """Register a local fine-tuned model by name with a callable inference function."""
        if not callable(model_fn):
            raise ValueError(f"[real_models] model_fn for '{name}' must be callable.")
        self._local_models[name] = model_fn
        print(f"[real_models] Registered local model '{name}'.")

    def estimate_cost(
        self,
        prompt: str,
        model: str,
        output_tokens: int = 200,
    ) -> float:
        """Estimate cost via src.utils.estimate_cost; returns 0.0 for Ollama/local models."""
        if model in self._local_models:
            return 0.0
        spec = self.SUPPORTED_MODELS.get(model)
        if spec is None:
            return 0.0
        if spec["provider"] == "ollama":
            return 0.0
        try:
            from .utils import estimate_cost as _estimate_cost  # type: ignore
        except ImportError:
            try:
                from utils import estimate_cost as _estimate_cost  # type: ignore
            except ImportError:
                print("[real_models] utils.estimate_cost not importable; returning 0.0")
                return 0.0
        try:
            return float(_estimate_cost(prompt, output_tokens, model=spec["model_id"]))
        except Exception as e:
            print(f"[real_models] estimate_cost failed for '{model}': {e}")
            return 0.0

    # ------------------------------------------------------------------
    # Provider dispatch
    # ------------------------------------------------------------------

    def _generate_claude(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int,
        system: Optional[str],
    ) -> str:
        """Generate via the underlying LLMClient on Claude (path A or C)."""
        if self._llm is None or getattr(self._llm, "path", None) not in ("A", "C"):
            return f"[skipped: claude unavailable; LLMClient path must be 'A' or 'C']"
        try:
            response = self._llm.generate(
                prompt=prompt,
                system=system,
                model=model_id,
                max_tokens=max_tokens,
                use_claude=True,
            )
        except TypeError:
            # Older signatures may not support use_claude kwarg.
            response = self._llm.generate(
                prompt=prompt,
                system=system,
                model=model_id,
                max_tokens=max_tokens,
            )
        except Exception as e:
            print(f"[real_models] Claude call failed: {e}")
            return f"[skipped: claude error: {e}]"

        if isinstance(response, dict):
            if "error" in response:
                return f"[skipped: claude error: {response['error']}]"
            return str(response.get("content", ""))
        return str(response)

    def _generate_openai(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int,
        system: Optional[str],
    ) -> str:
        """Generate via OpenAI chat.completions (skips cleanly if no client)."""
        if self._openai_client is None:
            return "[skipped: openai unavailable; set OPENAI_API_KEY and pip install openai]"

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            completion = self._openai_client.chat.completions.create(
                model=model_id,
                messages=messages,
                max_tokens=max_tokens,
            )
            return completion.choices[0].message.content or ""
        except Exception as e:
            print(f"[real_models] OpenAI call failed: {e}")
            return f"[skipped: openai error: {e}]"

    def _generate_ollama(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int,
        system: Optional[str],
    ) -> str:
        """Generate via the underlying LLMClient on Ollama (path B or C)."""
        if self._llm is None or getattr(self._llm, "path", None) not in ("B", "C"):
            return "[skipped: ollama unavailable; LLMClient path must be 'B' or 'C']"
        try:
            response = self._llm.generate(
                prompt=prompt,
                system=system,
                model=model_id,
                max_tokens=max_tokens,
                use_claude=False,
            )
        except TypeError:
            response = self._llm.generate(
                prompt=prompt,
                system=system,
                model=model_id,
                max_tokens=max_tokens,
            )
        except Exception as e:
            print(f"[real_models] Ollama call failed: {e}")
            return f"[skipped: ollama error: {e}]"

        if isinstance(response, dict):
            if "error" in response:
                return f"[skipped: ollama error: {response['error']}]"
            return str(response.get("content", ""))
        return str(response)


# ---------------------------------------------------------------------------
# Local fine-tuned adapter wrapper
# ---------------------------------------------------------------------------

def make_inference_fn_from_adapter(
    adapter_path: str,
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    backend: str = "hf",
    max_new_tokens: int = 200,
) -> Callable[[str], str]:
    """Build a model_fn(prompt)->str that loads a fine-tuned adapter (HF or MLX, lazy imports)."""
    backend_norm = (backend or "hf").lower()
    print(
        f"[real_models] make_inference_fn_from_adapter: "
        f"backend={backend_norm}, base_model={base_model}, adapter_path={adapter_path}"
    )

    state: dict[str, Any] = {"loaded": False}

    if backend_norm == "mlx":
        def _mlx_fn(prompt: str) -> str:
            """Inference via mlx_lm with adapter loaded once and cached in closure."""
            if not state["loaded"]:
                try:
                    from mlx_lm import load as mlx_load  # lazy
                except ImportError:
                    raise ImportError(
                        "[real_models] mlx_lm not installed. Install with: pip install mlx-lm"
                    )
                print(f"[real_models] Loading MLX model {base_model} + adapter {adapter_path}")
                model, tokenizer = mlx_load(base_model, adapter_path=adapter_path)
                state["model"] = model
                state["tokenizer"] = tokenizer
                state["loaded"] = True

            try:
                from mlx_lm import generate as mlx_generate  # lazy
            except ImportError:
                raise ImportError(
                    "[real_models] mlx_lm not installed. Install with: pip install mlx-lm"
                )

            try:
                response = mlx_generate(
                    state["model"],
                    state["tokenizer"],
                    prompt=prompt,
                    max_tokens=max_new_tokens,
                    verbose=False,
                )
                return str(response)
            except Exception as e:
                print(f"[real_models] MLX inference failed: {e}")
                return f"[error: mlx inference failed: {e}]"

        return _mlx_fn

    # HF path (default): wrap SFTRunner.generate() so adapter+base load once.
    def _hf_fn(prompt: str) -> str:
        """Inference via SFTRunner (HF backend) with adapter loaded once and cached in closure."""
        if not state["loaded"]:
            try:
                from .sft_trainer import SFTRunner  # type: ignore
            except ImportError:
                from sft_trainer import SFTRunner  # type: ignore

            print(
                f"[real_models] Initializing HF SFTRunner for inference "
                f"(base={base_model}, adapter={adapter_path})"
            )
            runner = SFTRunner(backend="hf", base_model=base_model)
            runner._adapter_path = adapter_path  # tell it where to load adapter from
            state["runner"] = runner
            state["loaded"] = True

        runner = state["runner"]
        try:
            return str(runner.generate(prompt, max_new_tokens=max_new_tokens))
        except Exception as e:
            print(f"[real_models] HF inference failed: {e}")
            return f"[error: hf inference failed: {e}]"

    return _hf_fn
