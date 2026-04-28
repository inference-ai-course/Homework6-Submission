"""rejection_sampling.py — LLM-as-judge rejection sampling for Week 6.

Implements:
  - multi_criteria_judge: per-record CoT + multi-criterion scoring
  - rejection_sample:     iterative top-k filtering with stricter rounds
  - crowd_judge:          aggregate scores from multiple judge models
  - save_rejection_results

Designed to work both with a real LLMClient and with stub `judge_fn`s for
deterministic testing (no module-level LLM dependency).
"""

from __future__ import annotations

import json
import os
import statistics
from typing import Any, Callable, Optional


__all__ = [
    "DEFAULT_CRITERIA",
    "multi_criteria_judge",
    "rejection_sample",
    "crowd_judge",
    "save_rejection_results",
]


DEFAULT_CRITERIA: tuple[str, ...] = ("relevance", "specificity", "factuality", "diversity")


_CRITERIA_RUBRIC: dict[str, str] = {
    "relevance": "1 = off-topic; 3 = on-topic but generic; 5 = squarely on-topic and useful.",
    "specificity": "1 = vague platitudes; 3 = some concrete details; 5 = highly specific, with concrete examples/numbers.",
    "factuality": "1 = factually wrong or fabricated; 3 = mostly accurate; 5 = clearly correct and well-grounded.",
    "diversity": "1 = duplicates a common pattern; 3 = somewhat distinctive; 5 = a fresh angle / well-differentiated.",
}


def _parse_json_obj(raw: str) -> dict:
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


def _build_judge_prompt(
    record: dict,
    criteria: tuple[str, ...],
    use_cot: bool,
    stricter: bool = False,
) -> tuple[str, str]:
    """Construct (system, prompt) for a multi-criteria judge call."""
    rubric_lines = []
    for c in criteria:
        rubric_lines.append(f"  - {c}: {_CRITERIA_RUBRIC.get(c, '1=poor, 3=ok, 5=excellent')}")
    rubric = "\n".join(rubric_lines)

    system = (
        "You are a meticulous LLM-as-judge for an interview-prep dataset. "
        "Score each record per the rubric. Be calibrated; do not inflate scores."
    )
    if stricter:
        system += (
            " You are now in a STRICT pass: among already-quality records, identify "
            "the truly exceptional ones. Reserve 5 for outstanding examples; default "
            "to 3 for merely-good ones."
        )

    cot_block = (
        '"reasoning": "<2-4 sentences of chain-of-thought>",\n  '
        if use_cot
        else '"reasoning": "<one short sentence>",\n  '
    )
    score_fields = ",\n  ".join(f'"{c}": <1-5 integer>' for c in criteria)

    prompt = (
        "Rate the following record on each criterion (1-5).\n"
        f"RUBRIC:\n{rubric}\n\n"
        f"Question: {record.get('question','')}\n"
        f"Answer:   {record.get('answer','')}\n"
        f"Category: {record.get('category','unknown')}\n\n"
        "Return ONLY a JSON object with this exact shape:\n"
        "{\n  "
        f"{cot_block}"
        f"{score_fields}\n"
        "}\n"
        "No markdown outside the object."
    )
    return system, prompt


def multi_criteria_judge(
    record: dict,
    llm_client: Any,
    criteria: tuple[str, ...] = DEFAULT_CRITERIA,
    judge_model: Optional[str] = None,
    use_cot: bool = True,
    stricter: bool = False,
) -> dict:
    """Score a record on each criterion (1-5) via LLM-as-judge; return scores + reasoning."""
    system, prompt = _build_judge_prompt(record, criteria, use_cot, stricter=stricter)

    kwargs: dict[str, Any] = {"system": system, "max_tokens": 512}
    if judge_model is not None:
        kwargs["model"] = judge_model
    try:
        kwargs.setdefault("temperature", 0.0)
    except Exception:
        pass

    response = llm_client.generate(prompt, **kwargs)
    if isinstance(response, dict) and "error" in response:
        print(f"[rejection_sampling] judge error: {response['error']}")
        # Fall back to neutral scores so the pipeline keeps moving.
        scores = {c: 3 for c in criteria}
        return {
            "scores": scores,
            "mean_score": float(statistics.mean(scores.values())),
            "reasoning": f"judge_error: {response.get('error','unknown')}",
        }

    raw = (response or {}).get("content", "") if isinstance(response, dict) else str(response)
    obj = _parse_json_obj(raw)

    scores: dict[str, int] = {}
    for c in criteria:
        try:
            v = int(round(float(obj.get(c, 3))))
        except (TypeError, ValueError):
            v = 3
        scores[c] = max(1, min(5, v))

    mean_score = float(statistics.mean(scores.values())) if scores else 0.0
    reasoning = obj.get("reasoning", "") or ""

    return {
        "scores": scores,
        "mean_score": mean_score,
        "reasoning": reasoning,
    }


def _default_judge_fn(llm_client: Any, criteria: tuple[str, ...], stricter: bool):
    """Build a closure that defers to multi_criteria_judge with the supplied client."""
    def _judge(record: dict) -> dict:
        return multi_criteria_judge(
            record,
            llm_client=llm_client,
            criteria=criteria,
            use_cot=True,
            stricter=stricter,
        )
    return _judge


def rejection_sample(
    records: list[dict],
    n_keep: int,
    judge_fn: Optional[Callable[[dict], dict]] = None,
    llm_client: Any = None,
    iterative: bool = True,
    n_rounds: int = 3,
    refinement_threshold: float = 4.0,
    criteria: tuple[str, ...] = DEFAULT_CRITERIA,
) -> list[dict]:
    """Score records, optionally re-judge in stricter rounds, return top-n_keep by mean_score."""
    if not records:
        print("[rejection_sampling] rejection_sample: no input records, returning [].")
        return []

    if judge_fn is None and llm_client is None:
        raise ValueError(
            "[rejection_sampling] Provide either judge_fn or llm_client to rejection_sample()."
        )

    n_keep = max(1, int(n_keep))
    print(
        f"[rejection_sampling] rejection_sample start: n_in={len(records)} "
        f"n_keep={n_keep} iterative={iterative} n_rounds={n_rounds}"
    )

    # ---- Round 1: score all -------------------------------------------------
    round1_judge = judge_fn or _default_judge_fn(llm_client, criteria, stricter=False)

    scored: list[dict] = []
    for i, rec in enumerate(records):
        try:
            verdict = round1_judge(rec)
        except Exception as e:  # noqa: BLE001
            print(f"[rejection_sampling]   round 1 judge error on record {i}: {e}")
            verdict = {
                "scores": {c: 3 for c in criteria},
                "mean_score": 3.0,
                "reasoning": f"judge_exception: {e}",
            }
        new_rec = {**rec, "judge_scores": verdict}
        scored.append(new_rec)
        if (i + 1) % 10 == 0 or (i + 1) == len(records):
            print(f"[rejection_sampling]   round 1: scored {i+1}/{len(records)}")

    scored.sort(key=lambda r: r["judge_scores"].get("mean_score", 0.0), reverse=True)
    if not iterative or n_rounds <= 1:
        kept = scored[:n_keep]
        mean_kept = (
            statistics.mean(r["judge_scores"].get("mean_score", 0.0) for r in kept)
            if kept else 0.0
        )
        print(
            f"[rejection_sampling] single-round done: kept {len(kept)}/{len(records)} "
            f"mean_score(kept)={mean_kept:.3f}"
        )
        return kept

    # Keep the top 2*n_keep going into the strict rounds (or all if fewer).
    survivors = scored[: max(2 * n_keep, n_keep)]
    dropped_r1 = len(scored) - len(survivors)
    print(
        f"[rejection_sampling]   round 1 done: kept top {len(survivors)} of {len(scored)} "
        f"(dropped {dropped_r1})"
    )

    # ---- Stricter rounds ----------------------------------------------------
    for r in range(2, n_rounds + 1):
        strict_judge = judge_fn or _default_judge_fn(llm_client, criteria, stricter=True)
        rescored: list[dict] = []
        for i, rec in enumerate(survivors):
            try:
                verdict = strict_judge(rec)
            except Exception as e:  # noqa: BLE001
                print(f"[rejection_sampling]   round {r} judge error on record {i}: {e}")
                verdict = rec.get("judge_scores", {
                    "scores": {c: 3 for c in criteria},
                    "mean_score": 3.0,
                    "reasoning": f"judge_exception: {e}",
                })
            new_rec = {**rec, "judge_scores": verdict}
            rescored.append(new_rec)

        rescored.sort(key=lambda r_: r_["judge_scores"].get("mean_score", 0.0), reverse=True)

        # On the last round we trim to n_keep; otherwise narrow to ~1.5*n_keep.
        if r == n_rounds:
            target = n_keep
        else:
            target = max(n_keep, int(1.5 * n_keep))

        before = len(survivors)
        survivors = rescored[:target]

        # Threshold-based prune: drop anything below refinement_threshold once we're past
        # round 1, but only if at least n_keep survivors remain afterwards.
        threshold_pruned = [
            r_ for r_ in survivors
            if r_["judge_scores"].get("mean_score", 0.0) >= refinement_threshold
        ]
        if len(threshold_pruned) >= n_keep:
            survivors = threshold_pruned[:target]

        dropped = before - len(survivors)
        mean_kept = (
            statistics.mean(r_["judge_scores"].get("mean_score", 0.0) for r_ in survivors)
            if survivors else 0.0
        )
        print(
            f"[rejection_sampling]   round {r}: kept {len(survivors)} "
            f"(dropped {dropped}) mean_score={mean_kept:.3f}"
        )

    kept = survivors[:n_keep]
    mean_final = (
        statistics.mean(r["judge_scores"].get("mean_score", 0.0) for r in kept)
        if kept else 0.0
    )
    print(
        f"[rejection_sampling] iterative done: final kept {len(kept)}/{len(records)} "
        f"mean_score(kept)={mean_final:.3f}"
    )
    return kept


def crowd_judge(
    record: dict,
    llm_clients: list,
    criteria: tuple[str, ...] = DEFAULT_CRITERIA,
) -> dict:
    """Run multi_criteria_judge with multiple judges; return mean + consensus + individuals."""
    if not llm_clients:
        raise ValueError("[rejection_sampling] crowd_judge requires at least one llm_client.")

    individual: list[dict] = []
    for i, client in enumerate(llm_clients):
        try:
            verdict = multi_criteria_judge(record, llm_client=client, criteria=criteria)
        except Exception as e:  # noqa: BLE001
            print(f"[rejection_sampling]   crowd_judge client {i} error: {e}")
            verdict = {
                "scores": {c: 3 for c in criteria},
                "mean_score": 3.0,
                "reasoning": f"judge_exception: {e}",
            }
        individual.append(verdict)

    # Mean of each criterion across judges.
    mean_scores: dict[str, float] = {}
    for c in criteria:
        vals = [float(v["scores"].get(c, 3)) for v in individual]
        mean_scores[c] = float(statistics.mean(vals)) if vals else 0.0

    # Consensus: 1 - mean(stddev_per_criterion / 4) clamped to [0,1].
    # (Max possible stddev across [1,5] integers is 2.0, so dividing by 4 gives ~[0,0.5].)
    consensus_components: list[float] = []
    for c in criteria:
        vals = [float(v["scores"].get(c, 3)) for v in individual]
        if len(vals) >= 2:
            consensus_components.append(statistics.pstdev(vals))
        else:
            consensus_components.append(0.0)
    avg_std = statistics.mean(consensus_components) if consensus_components else 0.0
    vote_consensus = max(0.0, min(1.0, 1.0 - (avg_std / 2.0)))

    return {
        "mean_scores": mean_scores,
        "vote_consensus": float(vote_consensus),
        "individual": individual,
    }


def save_rejection_results(records: list[dict], stats: dict, path: str) -> None:
    """Save kept records + summary stats to a JSON file, creating parent dirs."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"stats": stats, "records": records}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(
        f"[rejection_sampling] save_rejection_results wrote {path} "
        f"({len(records)} records)"
    )
