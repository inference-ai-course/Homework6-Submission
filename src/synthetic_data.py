"""synthetic_data.py — Synthetic instruction dataset builder (Week 6, refactored).

Refactored from HW5: now accepts an `LLMClient` directly and uses `.generate()`,
eliminating the `_ClaudeClientShim` wrapper that HW5 needed in NB03.
"""

from __future__ import annotations

import json
from typing import Any


_PRICE_PER_INPUT_TOKEN  = 3e-6   # claude-sonnet-4-6 input
_PRICE_PER_OUTPUT_TOKEN = 15e-6  # claude-sonnet-4-6 output
_WARN_THRESHOLD_USD     = 1.0
_ABORT_THRESHOLD_USD    = 5.0


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


class SyntheticDatasetBuilder:
    """
    Distilabel-inspired synthetic instruction dataset builder.

    Pipeline: seed_from_corpus() -> expand() -> critique_and_filter() -> save()

    Accepts any client with `.generate(prompt, system, max_tokens) -> dict`
    that returns `{"content": str, "model": str, "usage": {"input_tokens", "output_tokens"}}`.
    The course `LLMClient` matches this contract.

    Cost guard: warns at $1 spend, aborts at $5.
    """

    def __init__(self, llm_client: Any, max_budget_usd: float = _ABORT_THRESHOLD_USD) -> None:
        self._client = llm_client
        self._max_budget = max_budget_usd
        self._spent_usd: float = 0.0
        if not hasattr(llm_client, "generate"):
            raise TypeError(
                "[synthetic_data] llm_client must have a .generate(prompt, system, max_tokens) method. "
                "Pass an LLMClient instance from src.llm_client."
            )
        print(f"[synthetic_data] SyntheticDatasetBuilder initialised (budget cap: ${max_budget_usd:.2f})")

    def _call(self, prompt: str, system: str = "", max_tokens: int = 1024) -> str:
        """Send a prompt via llm_client.generate() and return the text response."""
        self._check_budget()
        kwargs: dict = {"max_tokens": max_tokens}
        if system:
            kwargs["system"] = system
        response = self._client.generate(prompt, **kwargs)

        if "error" in response:
            raise RuntimeError(f"[synthetic_data] LLM error: {response['error']}")

        text: str = response.get("content", "")
        usage = response.get("usage", {})
        in_toks  = usage.get("input_tokens",  _estimate_tokens(prompt + system))
        out_toks = usage.get("output_tokens", _estimate_tokens(text))
        cost = in_toks * _PRICE_PER_INPUT_TOKEN + out_toks * _PRICE_PER_OUTPUT_TOKEN
        self._spent_usd += cost
        self._warn_if_needed()
        return text

    def _check_budget(self) -> None:
        if self._spent_usd >= self._max_budget:
            raise RuntimeError(
                f"[synthetic_data] Budget cap of ${self._max_budget:.2f} reached "
                f"(spent: ${self._spent_usd:.4f}). Aborting."
            )

    def _warn_if_needed(self) -> None:
        if self._spent_usd >= _WARN_THRESHOLD_USD:
            # one-shot warning
            if not getattr(self, "_warned", False):
                print(
                    f"[synthetic_data] WARNING: cumulative spend ${self._spent_usd:.4f} "
                    f"crossed ${_WARN_THRESHOLD_USD:.2f}."
                )
                self._warned = True

    def _parse_json_list(self, raw: str, fallback_key: str = "items") -> list[dict]:
        """Extract a JSON array from a possibly fenced LLM response."""
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict) and fallback_key in parsed:
                return parsed[fallback_key]
        except json.JSONDecodeError:
            pass
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end != -1:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
        print(f"[synthetic_data] Could not parse JSON list from response; returning empty list.")
        return []

    def seed_from_corpus(self, corpus_text: str, n_seeds: int = 20) -> list[dict]:
        """Generate n_seeds Q&A pairs grounded in corpus_text."""
        print(f"[synthetic_data] Generating {n_seeds} seed Q&A pairs from corpus ({len(corpus_text)} chars)...")
        system = (
            "You are a dataset curator. Produce high-quality instruction-tuning examples "
            "grounded strictly in the provided text. Do NOT use real personal data "
            "(real names, emails, phone numbers, addresses) — keep examples synthetic."
        )
        prompt = (
            f"Read the following text and generate exactly {n_seeds} diverse question-answer pairs "
            "that cover the most important facts, skills, and details in it.\n\n"
            "Return ONLY a JSON array where each element is:\n"
            '  {"question": "<question>", "answer": "<detailed answer>"}\n\n'
            "No markdown outside the JSON array.\n\n"
            f"TEXT:\n{corpus_text[:6000]}"
        )
        raw = self._call(prompt, system=system, max_tokens=4096)
        seeds = self._parse_json_list(raw)
        results: list[dict] = []
        for i, item in enumerate(seeds[:n_seeds]):
            record = {
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "source": "seed",
            }
            results.append(record)
            print(f"  [{i+1}/{n_seeds}] Q: {record['question'][:80]}")
        print(f"[synthetic_data] seed_from_corpus done: {len(results)} seeds (spent: ${self._spent_usd:.4f})")
        return results

    def expand(self, seeds: list[dict], factor: int = 3) -> list[dict]:
        """Generate `factor` variations per seed; return seeds + variations."""
        print(f"[synthetic_data] Expanding {len(seeds)} seeds by factor {factor}...")
        all_records: list[dict] = list(seeds)

        for i, seed in enumerate(seeds):
            self._check_budget()
            prompt = (
                f"Given this Q&A pair, generate {factor} diverse variations. "
                "Rephrase the question differently each time and elaborate or reframe the answer.\n\n"
                f"Original question: {seed['question']}\n"
                f"Original answer: {seed['answer']}\n\n"
                "Return ONLY a JSON array, each element:\n"
                '  {"question": "<rephrased>", "answer": "<elaborated>"}\n'
                "No markdown outside the array."
            )
            raw = self._call(prompt, max_tokens=2048)
            variations = self._parse_json_list(raw)
            count = 0
            for item in variations[:factor]:
                all_records.append({
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "source": f"expand_seed_{i}",
                })
                count += 1
            print(f"  Seed {i+1}/{len(seeds)}: added {count} variations (spent: ${self._spent_usd:.4f})")

        print(
            f"[synthetic_data] expand done: {len(seeds)} seeds + {len(all_records)-len(seeds)} variations "
            f"= {len(all_records)} total"
        )
        return all_records

    def critique_and_filter(self, records: list[dict], min_score: float = 3.0) -> list[dict]:
        """Score each record 1-5; keep score >= min_score."""
        print(f"[synthetic_data] Scoring {len(records)} records (min_score={min_score})...")
        scored: list[dict] = []
        score_counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

        for i, rec in enumerate(records):
            self._check_budget()
            prompt = (
                "Rate this Q&A pair 1-5 for quality:\n"
                "  1 = irrelevant/wrong\n"
                "  3 = adequate, somewhat specific\n"
                "  5 = highly relevant, specific, factually grounded\n\n"
                f"Question: {rec['question']}\n"
                f"Answer: {rec['answer']}\n\n"
                'Respond ONLY with JSON: {"score": <1-5>, "reason": "<one sentence>"}'
            )
            raw = self._call(prompt, max_tokens=256)
            try:
                text = raw.strip()
                if text.startswith("```"):
                    lines = text.splitlines()
                    text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
                obj = json.loads(text)
                score = float(obj.get("score", 0))
                reason = obj.get("reason", "")
            except (json.JSONDecodeError, ValueError):
                score = 0.0
                reason = "parse error"
            int_score = max(1, min(5, round(score)))
            score_counts[int_score] = score_counts.get(int_score, 0) + 1
            scored.append({**rec, "score": score, "score_reason": reason})
            if (i + 1) % 10 == 0 or i == len(records) - 1:
                print(f"  Scored {i+1}/{len(records)} (spent: ${self._spent_usd:.4f})")

        kept = [r for r in scored if r["score"] >= min_score]
        print(f"[synthetic_data] Score distribution: {score_counts}")
        print(f"[synthetic_data] critique_and_filter: kept {len(kept)}/{len(records)} (score >= {min_score})")
        return kept

    def to_chatml(
        self,
        records: list[dict],
        system_prompt: str = "You are a helpful assistant.",
    ) -> list[dict]:
        """Convert {question, answer} records to {messages: [...]} format."""
        converted: list[dict] = []
        for rec in records:
            converted.append({
                "messages": [
                    {"role": "system",    "content": system_prompt},
                    {"role": "user",      "content": rec["question"]},
                    {"role": "assistant", "content": rec["answer"]},
                ]
            })
        print(f"[synthetic_data] to_chatml: converted {len(converted)} records")
        return converted

    def save(self, records: list[dict], path: str) -> None:
        """Save records to JSONL via data_prep.save_jsonl."""
        try:
            from .data_prep import save_jsonl
        except ImportError:
            from data_prep import save_jsonl
        save_jsonl(records, path)
        print(
            f"[synthetic_data] Save complete: {len(records)} records -> {path} "
            f"(total spend: ${self._spent_usd:.4f})"
        )
