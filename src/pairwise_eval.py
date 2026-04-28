"""Week 6: Pairwise LLM-as-judge evaluation with Elo tournament ranking."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Pairwise judge
# ---------------------------------------------------------------------------

class PairwiseJudge:
    """LLM-as-judge for pairwise comparison with anonymous A/B labels and order randomization."""

    DEFAULT_CRITERIA = (
        "Which response better answers the user's question with concrete, accurate detail? "
        "Consider factuality, helpfulness, specificity. Ignore length and formatting."
    )

    def __init__(
        self,
        llm_client: Any,
        criteria_text: Optional[str] = None,
        judge_model: Optional[str] = None,
        seed: int = 42,
    ):
        """Initialize pairwise judge with an LLMClient, optional criteria, and seed."""
        self.llm_client = llm_client
        self.criteria_text = criteria_text or self.DEFAULT_CRITERIA
        self.judge_model = judge_model
        self._rng = random.Random(seed)
        print(
            f"[pairwise_eval] PairwiseJudge initialized "
            f"(judge_model={judge_model or 'default'}, seed={seed})"
        )

    def compare(self, prompt: str, response_a: str, response_b: str) -> str:
        """Compare two responses; randomizes order, parses verdict, returns 'A', 'B', or 'tie'."""
        swap = self._rng.choice([True, False])
        if swap:
            resp_x, resp_y = response_b, response_a
        else:
            resp_x, resp_y = response_a, response_b

        judge_prompt = self._build_judge_prompt(prompt, resp_x, resp_y)

        try:
            kwargs: dict[str, Any] = {
                "prompt": judge_prompt,
                "system": "You are an impartial expert evaluator. Output the verdict in the requested format.",
                "max_tokens": 200,
            }
            if self.judge_model is not None:
                kwargs["model"] = self.judge_model
            response = self.llm_client.generate(**kwargs)
            content = response.get("content", "") if isinstance(response, dict) else str(response)
        except Exception as e:
            print(f"[pairwise_eval] Judge call failed: {e}")
            return "tie"

        verdict = self._parse_verdict(content)

        # De-randomize: if we swapped X<->Y at input, flip the answer back.
        if swap:
            if verdict == "A":
                verdict = "B"
            elif verdict == "B":
                verdict = "A"

        return verdict

    def _build_judge_prompt(self, prompt: str, resp_x: str, resp_y: str) -> str:
        """Build the judge prompt; resp_x is shown as 'Response A', resp_y as 'Response B'."""
        return (
            f"Evaluate two AI responses to the same user question.\n\n"
            f"Criteria:\n{self.criteria_text}\n\n"
            f"=== User Question ===\n{prompt}\n\n"
            f"=== Response A ===\n{resp_x}\n\n"
            f"=== Response B ===\n{resp_y}\n\n"
            f"Decide which response is better, or if they are roughly equivalent.\n"
            f"Respond on the LAST line with EXACTLY one of:\n"
            f"VERDICT: A\n"
            f"VERDICT: B\n"
            f"VERDICT: TIE\n"
            f"You may also (optionally) wrap the verdict as JSON: "
            f'{{"verdict": "A"}} | {{"verdict": "B"}} | {{"verdict": "TIE"}}'
        )

    def _parse_verdict(self, text: str) -> str:
        """Parse 'A', 'B', or 'tie' from judge output (regex + JSON fallback)."""
        if not text:
            return "tie"

        # Try JSON-style verdict first
        json_match = re.search(r'"verdict"\s*:\s*"([ABTab tieIE]+)"', text)
        if json_match:
            raw = json_match.group(1).strip().upper()
            if raw == "A":
                return "A"
            if raw == "B":
                return "B"
            if raw in ("TIE", "T"):
                return "tie"

        # Try VERDICT: <X> pattern (case insensitive)
        verdict_match = re.search(r"VERDICT\s*[:\-]\s*([ABT][A-Z]*)", text, re.IGNORECASE)
        if verdict_match:
            raw = verdict_match.group(1).strip().upper()
            if raw.startswith("A"):
                return "A"
            if raw.startswith("B"):
                return "B"
            if raw.startswith("T"):
                return "tie"

        # Last-line fallback
        last_line = text.strip().splitlines()[-1].strip().upper()
        if last_line in ("A", "RESPONSE A", "ANSWER A"):
            return "A"
        if last_line in ("B", "RESPONSE B", "ANSWER B"):
            return "B"
        if "TIE" in last_line:
            return "tie"

        return "tie"


# ---------------------------------------------------------------------------
# Elo tournament
# ---------------------------------------------------------------------------

class EloTournament:
    """Online Elo rating system for pairwise model comparisons."""

    def __init__(self, initial_rating: float = 1000.0, k: float = 32.0):
        """Initialize an Elo tournament with the given starting rating and K-factor."""
        self.ratings: dict[str, float] = {}
        self.history: list[dict] = []
        self.k = k
        self.initial_rating = initial_rating
        print(
            f"[pairwise_eval] EloTournament initialized "
            f"(initial_rating={initial_rating}, k={k})"
        )

    def add_player(self, name: str) -> None:
        """Register a new player at initial_rating (no-op if already present)."""
        if name not in self.ratings:
            self.ratings[name] = float(self.initial_rating)
            print(f"[pairwise_eval] Added player '{name}' at rating {self.initial_rating}")

    def expected_score(self, rating_self: float, rating_opp: float) -> float:
        """Return 1 / (1 + 10^((rating_opp - rating_self) / 400))."""
        return 1.0 / (1.0 + 10.0 ** ((rating_opp - rating_self) / 400.0))

    def update(self, model_a: str, model_b: str, outcome: str) -> tuple[float, float]:
        """Update Elo ratings in place from an A/B/tie outcome; returns new (rating_a, rating_b)."""
        self.add_player(model_a)
        self.add_player(model_b)

        ra = self.ratings[model_a]
        rb = self.ratings[model_b]

        ea = self.expected_score(ra, rb)
        eb = self.expected_score(rb, ra)

        outcome_norm = outcome.lower() if isinstance(outcome, str) else "tie"
        if outcome_norm == "a":
            sa, sb = 1.0, 0.0
        elif outcome_norm == "b":
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5

        new_ra = ra + self.k * (sa - ea)
        new_rb = rb + self.k * (sb - eb)

        self.ratings[model_a] = new_ra
        self.ratings[model_b] = new_rb

        record = {
            "model_a": model_a,
            "model_b": model_b,
            "outcome": outcome_norm if outcome_norm in ("a", "b") else "tie",
            "rating_a_before": ra,
            "rating_b_before": rb,
            "rating_a_after": new_ra,
            "rating_b_after": new_rb,
            "expected_a": ea,
            "expected_b": eb,
            "k": self.k,
        }
        self.history.append(record)

        return new_ra, new_rb

    def rankings(self) -> list[tuple[str, float]]:
        """Return [(name, rating), ...] sorted descending by rating."""
        return sorted(self.ratings.items(), key=lambda kv: kv[1], reverse=True)

    def set_k(self, new_k: float) -> None:
        """Update K-factor (e.g., burn-in K=32 then K=16 for stabilization)."""
        print(f"[pairwise_eval] EloTournament K updated: {self.k} -> {new_k}")
        self.k = float(new_k)


# ---------------------------------------------------------------------------
# Tournament runner
# ---------------------------------------------------------------------------

def run_tournament(
    models: dict[str, Callable[[str], str]],
    prompts: list[str],
    judge: PairwiseJudge,
    n_rounds: int = 1,
    pair_strategy: str = "round_robin",
    initial_rating: float = 1000.0,
    k: float = 32.0,
    seed: int = 0,
) -> dict:
    """Run pairwise tournament: cache responses, compare every pair on every prompt, update Elo."""
    print(
        f"[pairwise_eval] Tournament starting: "
        f"{len(models)} models x {len(prompts)} prompts x {n_rounds} rounds, strategy={pair_strategy}"
    )

    elo = EloTournament(initial_rating=initial_rating, k=k)
    for name in models:
        elo.add_player(name)

    # Step 1: generate (and cache) every model's response for every prompt.
    responses: dict[str, dict[str, str]] = {}
    for p_idx, prompt in enumerate(prompts):
        responses[prompt] = {}
        for name, fn in models.items():
            print(
                f"[pairwise_eval] Generating response: prompt {p_idx + 1}/{len(prompts)}, "
                f"model='{name}'"
            )
            try:
                output = fn(prompt)
                if not isinstance(output, str):
                    output = str(output)
            except Exception as e:
                print(f"[pairwise_eval] model_fn '{name}' failed: {e}")
                output = ""
            responses[prompt][name] = output

    # Step 2: enumerate ordered pairs.
    model_names = list(models.keys())
    pairs: list[tuple[str, str]] = []
    if pair_strategy == "round_robin":
        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                pairs.append((model_names[i], model_names[j]))
    elif pair_strategy == "random":
        rng = random.Random(seed)
        all_pairs = [
            (model_names[i], model_names[j])
            for i in range(len(model_names))
            for j in range(i + 1, len(model_names))
        ]
        rng.shuffle(all_pairs)
        pairs = all_pairs
    else:
        raise ValueError(
            f"[pairwise_eval] Unknown pair_strategy '{pair_strategy}'. "
            f"Choose 'round_robin' or 'random'."
        )

    # Step 3: judge every pair on every prompt, repeated n_rounds times.
    n_comparisons = 0
    for round_idx in range(n_rounds):
        print(f"[pairwise_eval] === Round {round_idx + 1}/{n_rounds} ===")
        for prompt in prompts:
            for (a, b) in pairs:
                resp_a = responses[prompt][a]
                resp_b = responses[prompt][b]
                outcome = judge.compare(prompt, resp_a, resp_b)
                elo.update(a, b, outcome)
                n_comparisons += 1
                print(
                    f"[pairwise_eval] [{a} vs {b}] outcome={outcome} "
                    f"-> {a}={elo.ratings[a]:.1f}, {b}={elo.ratings[b]:.1f}"
                )

    rankings = elo.rankings()
    print(f"[pairwise_eval] Tournament complete: {n_comparisons} comparisons")
    for rank, (name, rating) in enumerate(rankings, start=1):
        print(f"[pairwise_eval]   {rank}. {name}: {rating:.1f}")

    return {
        "rankings": rankings,
        "history": elo.history,
        "responses": responses,
        "n_comparisons": n_comparisons,
    }


def save_tournament(results: dict, path: str) -> None:
    """Save tournament results to JSON, creating parent dirs as needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    serialisable = {
        "rankings": [
            {"name": name, "rating": rating}
            for name, rating in results.get("rankings", [])
        ],
        "history": results.get("history", []),
        "responses": results.get("responses", {}),
        "n_comparisons": results.get("n_comparisons", 0),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, default=str)
    print(
        f"[pairwise_eval] Tournament saved to {out_path} "
        f"(n_comparisons={serialisable['n_comparisons']})"
    )
