"""synth_strategies.py — Synthetic data generation strategies for Week 6.

Three concrete strategies for producing labelled Q&A across interview-prep
categories (resume, behavioral, technical, scenario):

  - SelfInstructBuilder  — seed examples + temperature sweeps
  - DistillationBuilder  — corpus chunked + teacher-labelled
  - EvolutionaryBuilder  — seed pool + mutate/score/select rounds

Each builder shares a budget-guarded `_call()` helper, mirroring the pattern
in `synthetic_data.SyntheticDatasetBuilder`.
"""

from __future__ import annotations

import json
from typing import Any


__all__ = [
    "StrategyBuilder",
    "SelfInstructBuilder",
    "DistillationBuilder",
    "EvolutionaryBuilder",
    "CATEGORY_SEEDS",
]


_PRICE_PER_INPUT_TOKEN = 3e-6
_PRICE_PER_OUTPUT_TOKEN = 15e-6
_WARN_THRESHOLD_USD = 1.0


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Hardcoded seeds per category — small, realistic, interview-prep flavoured.
# ---------------------------------------------------------------------------
CATEGORY_SEEDS: dict[str, list[dict]] = {
    "resume": [
        {
            "question": "What programming languages does the candidate know?",
            "answer": "Python, TypeScript, Go, and SQL — listed under Skills, with Python and TypeScript appearing as primary languages on multiple shipped projects.",
        },
        {
            "question": "Summarize the candidate's most recent role and responsibilities.",
            "answer": "Senior ML Engineer at a series-B startup; led a 3-person team building a RAG-based product search API serving ~2M requests/day on AWS, owned latency SLOs, and mentored two junior engineers.",
        },
        {
            "question": "Which open-source contributions are highlighted on the resume?",
            "answer": "Maintainer of a 1.2k-star Python fine-tuning toolkit, plus merged PRs into Hugging Face transformers (tokenizer fix) and LangChain (retriever caching).",
        },
    ],
    "behavioral": [
        {
            "question": "Tell me about a time you handled a conflict on your team.",
            "answer": "Situation: two senior engineers disagreed on a database choice for a new service. Task: I was tech lead and needed alignment within a week. Action: I scoped a 2-day spike comparing both options on representative load, captured trade-offs in a doc, and ran a structured review meeting where each owner argued the other side. Result: we picked the option with lower p99 latency, both engineers signed off, and we shipped on schedule.",
        },
        {
            "question": "Describe a time you missed a deadline and what you learned.",
            "answer": "On a model evaluation deliverable I underestimated annotation time and slipped by a week. I learned to (1) timebox unknowns aggressively, (2) flag risk to my manager by mid-sprint instead of end, and (3) build a dependency map before committing dates. The next quarter I shipped on-time on three of three milestones.",
        },
        {
            "question": "Give an example of feedback you received and how you acted on it.",
            "answer": "My skip-level said my design docs were too implementation-focused and skipped problem framing. I added a one-page 'context + non-goals' header to my next three docs, asked a peer to review for clarity before sending, and the next quarter received explicit positive feedback in my review for crisper docs.",
        },
    ],
    "technical": [
        {
            "question": "Explain the difference between LoRA and QLoRA.",
            "answer": "LoRA decomposes weight updates into low-rank matrices A and B (W' = W + BA) so you train ~0.1–1% of params. QLoRA additionally quantizes the frozen base model to NF4 (4-bit) and uses paged optimizers, letting you fine-tune e.g. a 7B model on a single 24GB GPU with similar quality to LoRA.",
        },
        {
            "question": "Why do transformer models use multi-head attention instead of a single head?",
            "answer": "Multiple heads let the model attend to different relational subspaces in parallel — one head can track syntax, another long-range coreference, another positional patterns — and concatenating them gives a richer representation than a single softmax-weighted sum. It also splits the d_model dimension across heads so per-head cost is bounded.",
        },
        {
            "question": "What is the purpose of layer normalization in deep networks?",
            "answer": "LayerNorm normalizes activations across the feature dimension within each token, stabilizing training by preventing scale drift between layers. Unlike BatchNorm it doesn't depend on batch statistics, so it works with batch size 1 and with variable-length sequences — which is why transformers use it.",
        },
    ],
    "scenario": [
        {
            "question": "Your service is hitting a rate limit on a downstream API. Walk me through your fix.",
            "answer": "First I'd add exponential backoff with jitter on transient 429s and surface a clear retry-after header. Then I'd add a token-bucket rate limiter on our side keyed by tenant so one noisy customer can't starve others. Medium-term I'd batch requests where the API supports it, cache idempotent reads, and open a vendor conversation about a higher tier or burst allowance. Finally I'd add metrics + alerting on rate-limit hits per minute so this doesn't surprise us next time.",
        },
        {
            "question": "An ML model in production is slowly degrading in accuracy. How do you debug?",
            "answer": "Check for data drift first — compare feature distributions between training and recent production windows. Then verify the input pipeline hasn't silently changed (schema, units, encoding). Look at label drift if labels are available. If everything upstream looks fine, retrain on a recent window and A/B test against the current model. In parallel, set up shadow scoring + drift alerts so we catch the next regression earlier.",
        },
    ],
}


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class StrategyBuilder:
    """Abstract base for synthetic data strategies; subclasses implement .generate()."""

    CATEGORIES = ("resume", "behavioral", "technical", "scenario")

    def __init__(self, llm_client: Any, max_budget_usd: float = 5.0) -> None:
        if not hasattr(llm_client, "generate"):
            raise TypeError(
                "[synth_strategies] llm_client must have a .generate(prompt, system, max_tokens) method."
            )
        self._client = llm_client
        self._max_budget = float(max_budget_usd)
        self._spent_usd: float = 0.0
        self._warned: bool = False
        print(
            f"[synth_strategies] {self.__class__.__name__} initialised "
            f"(budget cap: ${self._max_budget:.2f})"
        )

    # -- budget-aware LLM helper -------------------------------------------------
    def _check_budget(self) -> None:
        """Raise RuntimeError if cumulative spend has reached the cap."""
        if self._spent_usd >= self._max_budget:
            raise RuntimeError(
                f"[synth_strategies] Budget cap of ${self._max_budget:.2f} reached "
                f"(spent: ${self._spent_usd:.4f}). Aborting."
            )

    def _warn_if_needed(self) -> None:
        """One-shot warning when crossing $1 cumulative spend."""
        if self._spent_usd >= _WARN_THRESHOLD_USD and not self._warned:
            print(
                f"[synth_strategies] WARNING: cumulative spend ${self._spent_usd:.4f} "
                f"crossed ${_WARN_THRESHOLD_USD:.2f}."
            )
            self._warned = True

    def _call(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float | None = None,
        model: str | None = None,
    ) -> str:
        """Send a prompt via llm_client.generate() and return the response text."""
        self._check_budget()
        kwargs: dict[str, Any] = {"max_tokens": max_tokens}
        if system:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        if model is not None:
            kwargs["model"] = model

        response = self._client.generate(prompt, **kwargs)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"[synth_strategies] LLM error: {response['error']}")

        text: str = (response or {}).get("content", "") if isinstance(response, dict) else str(response)
        usage = (response or {}).get("usage", {}) if isinstance(response, dict) else {}
        in_toks = usage.get("input_tokens", _estimate_tokens(prompt + (system or "")))
        out_toks = usage.get("output_tokens", _estimate_tokens(text))
        cost = in_toks * _PRICE_PER_INPUT_TOKEN + out_toks * _PRICE_PER_OUTPUT_TOKEN
        self._spent_usd += cost
        self._warn_if_needed()
        return text

    def _parse_json_list(self, raw: str) -> list[dict]:
        """Robust JSON-array extraction from a possibly fenced LLM response."""
        text = (raw or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict) and "items" in parsed:
                return parsed["items"]
        except json.JSONDecodeError:
            pass
        start = (raw or "").find("[")
        end = (raw or "").rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
        return []

    def _parse_json_obj(self, raw: str) -> dict:
        """Robust JSON-object extraction from a possibly fenced LLM response."""
        text = (raw or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        start = (raw or "").find("{")
        end = (raw or "").rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
        return {}

    @property
    def spent_usd(self) -> float:
        """Cumulative USD spent so far on LLM calls."""
        return self._spent_usd

    def generate(self, corpus: str, n: int, category: str) -> list[dict]:
        """Subclasses must implement this."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Self-Instruct
# ---------------------------------------------------------------------------
class SelfInstructBuilder(StrategyBuilder):
    """Self-Instruct: prompt LLM with category-specific seeds + temperature sweep."""

    _TEMPERATURES = (0.7, 0.9, 1.0)  # Anthropic caps temperature at 1.0

    def generate(self, corpus: str, n: int, category: str) -> list[dict]:
        """Generate n records for a category by cycling through temperature settings."""
        if category not in self.CATEGORIES:
            raise ValueError(f"[synth_strategies] Unknown category: {category!r}")
        seeds = CATEGORY_SEEDS.get(category, [])
        print(
            f"[synth_strategies] SelfInstructBuilder.generate "
            f"category={category} n={n} (seeds={len(seeds)})"
        )

        # Split n across temperatures roughly evenly.
        per_call = max(1, n // len(self._TEMPERATURES))
        plan: list[int] = [per_call] * len(self._TEMPERATURES)
        # top up the last bucket with the remainder
        plan[-1] += max(0, n - sum(plan))

        seed_block = "\n".join(
            f'  {{"question": {json.dumps(s["question"])}, "answer": {json.dumps(s["answer"])}}}'
            for s in seeds[:3]
        )

        system = (
            f"You are creating diverse {category} interview questions. "
            f'Each must include "category": "{category}". '
            "Avoid copying the seed examples verbatim — produce new, varied questions and answers. "
            "Do NOT use real personal data; keep examples synthetic."
        )

        records: list[dict] = []
        for i, k in enumerate(plan):
            if k <= 0:
                continue
            temp = self._TEMPERATURES[i % len(self._TEMPERATURES)]
            prompt = (
                f"Generate exactly {k} new {category} interview Q&A pairs.\n\n"
                "Seed examples (for style only — do NOT copy):\n"
                f"{seed_block}\n\n"
                f"Optional grounding context:\n{(corpus or '')[:1500]}\n\n"
                "Return ONLY a JSON array; each element:\n"
                f'  {{"question": "...", "answer": "...", "category": "{category}"}}\n'
                "No markdown outside the array."
            )
            raw = self._call(prompt, system=system, max_tokens=2048, temperature=temp)
            items = self._parse_json_list(raw)
            added = 0
            for item in items[:k]:
                q = item.get("question", "")
                a = item.get("answer", "")
                if not q or not a:
                    continue
                records.append({
                    "question": q,
                    "answer": a,
                    "source": "self_instruct",
                    "category": category,
                })
                added += 1
            print(
                f"[synth_strategies]   self_instruct temp={temp} "
                f"requested={k} parsed={added} (spent: ${self._spent_usd:.4f})"
            )

        print(
            f"[synth_strategies] SelfInstructBuilder done: produced {len(records)}/{n} "
            f"records (spent: ${self._spent_usd:.4f})"
        )
        return records[:n]


# ---------------------------------------------------------------------------
# Distillation
# ---------------------------------------------------------------------------
class DistillationBuilder(StrategyBuilder):
    """Distillation: chunk the corpus and ask a teacher LLM to label each chunk."""

    def __init__(
        self,
        llm_client: Any,
        teacher_model: str = "claude-sonnet-4-6",
        max_budget_usd: float = 5.0,
        n_chunks: int = 5,
        chunk_size: int = 500,
    ) -> None:
        super().__init__(llm_client, max_budget_usd=max_budget_usd)
        self.teacher_model = teacher_model
        self.n_chunks = max(1, int(n_chunks))
        self.chunk_size = max(100, int(chunk_size))
        print(
            f"[synth_strategies] DistillationBuilder teacher={self.teacher_model} "
            f"n_chunks={self.n_chunks} chunk_size={self.chunk_size}"
        )

    def _chunk(self, corpus: str) -> list[str]:
        """Split corpus into roughly self.n_chunks contiguous windows."""
        text = corpus or ""
        if not text:
            return []
        # Aim for n_chunks total, but respect chunk_size as a minimum width.
        target = max(self.n_chunks, 1)
        approx = max(self.chunk_size, len(text) // target)
        chunks: list[str] = []
        for i in range(0, len(text), approx):
            chunks.append(text[i : i + approx])
            if len(chunks) >= target:
                break
        # If corpus shorter than chunk_size, ensure at least one chunk
        if not chunks:
            chunks = [text]
        return chunks

    def generate(self, corpus: str, n: int, category: str) -> list[dict]:
        """Generate n records by distilling Q&A from chunked corpus via teacher model."""
        if category not in self.CATEGORIES:
            raise ValueError(f"[synth_strategies] Unknown category: {category!r}")

        chunks = self._chunk(corpus)
        if not chunks:
            print("[synth_strategies] DistillationBuilder: empty corpus, returning [].")
            return []

        per_chunk = max(1, n // len(chunks))
        # Top up: any leftover goes onto the first chunk.
        leftover = max(0, n - per_chunk * len(chunks))

        print(
            f"[synth_strategies] DistillationBuilder.generate "
            f"category={category} n={n} chunks={len(chunks)} per_chunk={per_chunk}"
        )

        system = (
            "You are an expert interview-prep curator acting as a teacher model. "
            f"Produce high-quality {category} Q&A pairs grounded in the provided chunk. "
            "Be specific, factually grounded, and avoid generic fluff. "
            'Each pair must include "category": "{cat}". No real personal data.'
        ).format(cat=category)

        records: list[dict] = []
        for ci, chunk in enumerate(chunks):
            target_k = per_chunk + (leftover if ci == 0 else 0)
            if target_k <= 0:
                continue
            prompt = (
                f"Extract exactly {target_k} {category} interview Q&A pairs from this chunk.\n\n"
                f"CHUNK ({len(chunk)} chars):\n{chunk}\n\n"
                "Return ONLY a JSON array; each element:\n"
                f'  {{"question": "...", "answer": "...", "category": "{category}"}}\n'
                "No markdown outside the array."
            )
            raw = self._call(
                prompt,
                system=system,
                max_tokens=2048,
                temperature=0.6,
                model=self.teacher_model,
            )
            items = self._parse_json_list(raw)
            added = 0
            for item in items[:target_k]:
                q = item.get("question", "")
                a = item.get("answer", "")
                if not q or not a:
                    continue
                records.append({
                    "question": q,
                    "answer": a,
                    "source": "distillation",
                    "category": category,
                    "chunk_index": ci,
                })
                added += 1
            print(
                f"[synth_strategies]   distill chunk {ci+1}/{len(chunks)} "
                f"requested={target_k} parsed={added} (spent: ${self._spent_usd:.4f})"
            )

        print(
            f"[synth_strategies] DistillationBuilder done: produced {len(records)}/{n} "
            f"records (spent: ${self._spent_usd:.4f})"
        )
        return records[:n]


# ---------------------------------------------------------------------------
# Evolutionary
# ---------------------------------------------------------------------------
class EvolutionaryBuilder(StrategyBuilder):
    """Evolutionary: seed pool, mutate via LLM, self-score, keep top-n; repeat."""

    _MUTATIONS = ("rephrase", "deepen", "broaden", "constrain")

    def __init__(
        self,
        llm_client: Any,
        n_rounds: int = 2,
        mutations_per_round: int = 2,
        max_budget_usd: float = 5.0,
    ) -> None:
        super().__init__(llm_client, max_budget_usd=max_budget_usd)
        self.n_rounds = max(1, int(n_rounds))
        self.mutations_per_round = max(1, int(mutations_per_round))
        print(
            f"[synth_strategies] EvolutionaryBuilder n_rounds={self.n_rounds} "
            f"mutations_per_round={self.mutations_per_round}"
        )

    def _seed_pool(self, corpus: str, n: int, category: str) -> list[dict]:
        """Generate the initial seed pool of size n for a category (round 0)."""
        seeds = CATEGORY_SEEDS.get(category, [])
        seed_block = "\n".join(
            f'  {{"question": {json.dumps(s["question"])}, "answer": {json.dumps(s["answer"])}}}'
            for s in seeds[:3]
        )
        system = (
            f"You generate {category} interview Q&A pairs grounded in the provided context. "
            "Keep examples synthetic and free of real personal data."
        )
        prompt = (
            f"Generate exactly {n} {category} interview Q&A pairs.\n\n"
            "Seed examples (for style):\n"
            f"{seed_block}\n\n"
            f"Context (optional):\n{(corpus or '')[:1500]}\n\n"
            "Return ONLY a JSON array; each element:\n"
            f'  {{"question": "...", "answer": "...", "category": "{category}"}}\n'
            "No markdown outside the array."
        )
        raw = self._call(prompt, system=system, max_tokens=2048, temperature=1.0)
        items = self._parse_json_list(raw)
        pool: list[dict] = []
        for item in items[:n]:
            q = item.get("question", "")
            a = item.get("answer", "")
            if not q or not a:
                continue
            pool.append({
                "question": q,
                "answer": a,
                "source": "evolutionary_seed",
                "category": category,
                "generation": 0,
            })
        return pool

    def _mutate(self, record: dict, mutation: str, category: str) -> dict | None:
        """Mutate a single record via the named operation; returns new record or None."""
        instructions = {
            "rephrase": "Rephrase the question with different wording while preserving meaning, and rewrite the answer in a fresh voice.",
            "deepen": "Make the question probe a deeper or follow-up aspect of the same topic, and expand the answer with more detail/nuance.",
            "broaden": "Generalize the question to a related, broader topic and write a correspondingly broader answer.",
            "constrain": "Add a specific constraint or scenario to the question (e.g., a particular tech stack, scale, or role level) and tailor the answer accordingly.",
        }
        op = instructions.get(mutation, instructions["rephrase"])
        system = (
            f"You are evolving {category} interview Q&A pairs. "
            "Output one new pair (not a list). Keep examples synthetic."
        )
        prompt = (
            f"MUTATION OPERATION: {mutation} — {op}\n\n"
            f"Original question: {record.get('question','')}\n"
            f"Original answer:   {record.get('answer','')}\n\n"
            "Return ONLY a JSON object:\n"
            f'  {{"question": "...", "answer": "...", "category": "{category}"}}\n'
            "No markdown outside the object."
        )
        raw = self._call(prompt, system=system, max_tokens=1024, temperature=1.0)
        obj = self._parse_json_obj(raw)
        q = obj.get("question", "")
        a = obj.get("answer", "")
        if not q or not a:
            return None
        return {
            "question": q,
            "answer": a,
            "source": f"evolutionary_{mutation}",
            "category": category,
            "generation": int(record.get("generation", 0)) + 1,
            "parent_q": record.get("question", ""),
        }

    def _score(self, record: dict, category: str) -> float:
        """LLM self-score 1-5 of a record; returns float, defaulting to 3.0 on parse failure."""
        prompt = (
            f"Rate this {category} interview Q&A pair 1-5 for overall quality "
            "(specificity, relevance, factual grounding, clarity).\n"
            f"Question: {record.get('question','')}\n"
            f"Answer:   {record.get('answer','')}\n\n"
            'Respond ONLY with JSON: {"score": <1-5>}'
        )
        raw = self._call(prompt, max_tokens=64, temperature=0.0)
        obj = self._parse_json_obj(raw)
        try:
            return float(obj.get("score", 3.0))
        except (TypeError, ValueError):
            return 3.0

    def generate(self, corpus: str, n: int, category: str) -> list[dict]:
        """Run seed + mutate + score + select for self.n_rounds rounds; return top-n."""
        if category not in self.CATEGORIES:
            raise ValueError(f"[synth_strategies] Unknown category: {category!r}")

        print(
            f"[synth_strategies] EvolutionaryBuilder.generate "
            f"category={category} n={n} rounds={self.n_rounds}"
        )

        # Round 0: seed pool
        pool = self._seed_pool(corpus, n, category)
        # If seed pool came back short, top up using a re-call (guarded by budget).
        if len(pool) < n:
            shortfall = n - len(pool)
            try:
                extra = self._seed_pool(corpus, shortfall, category)
                pool.extend(extra)
            except RuntimeError:
                pass
        pool = pool[: max(n, 1)]
        print(
            f"[synth_strategies]   round 0 seed_pool size={len(pool)} "
            f"(spent: ${self._spent_usd:.4f})"
        )

        # Subsequent rounds: mutate -> score -> keep top n
        for r in range(1, self.n_rounds + 1):
            mutants: list[dict] = []
            for rec in pool:
                for m_idx in range(self.mutations_per_round):
                    mutation = self._MUTATIONS[(r + m_idx) % len(self._MUTATIONS)]
                    try:
                        mut = self._mutate(rec, mutation, category)
                    except RuntimeError as e:
                        print(f"[synth_strategies]   mutate aborted: {e}")
                        mut = None
                    if mut is not None:
                        mutants.append(mut)

            combined = pool + mutants
            scored: list[tuple[float, dict]] = []
            for rec in combined:
                try:
                    s = self._score(rec, category)
                except RuntimeError as e:
                    print(f"[synth_strategies]   score aborted: {e}")
                    s = 0.0
                rec_with_score = {**rec, "evo_score": s}
                scored.append((s, rec_with_score))

            scored.sort(key=lambda t: t[0], reverse=True)
            pool = [rec for _, rec in scored[:n]]
            print(
                f"[synth_strategies]   round {r}: mutants={len(mutants)} "
                f"kept={len(pool)} top_score={scored[0][0] if scored else 0.0:.2f} "
                f"(spent: ${self._spent_usd:.4f})"
            )

        print(
            f"[synth_strategies] EvolutionaryBuilder done: returning {len(pool)}/{n} "
            f"records (spent: ${self._spent_usd:.4f})"
        )
        return pool[:n]
