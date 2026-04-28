"""diversity_metrics.py — Diversity metrics for synthetic Q&A datasets (Week 6).

Quantifies dataset diversity along several axes:
  - lexical (TF-IDF pairwise distance)
  - vocabulary richness (TTR + rough MTLD)
  - category balance
  - text-length spread

Heavy deps (sklearn, matplotlib, seaborn) are imported lazily inside the
functions that need them so simply importing this module stays cheap.
"""

from __future__ import annotations

import json
import os
import statistics
from typing import Optional


__all__ = [
    "lexical_diversity_tfidf",
    "category_distribution",
    "vocabulary_richness",
    "length_distribution",
    "diversity_report",
    "plot_diversity",
    "save_diversity_report",
]


def _tokenize(text: str) -> list[str]:
    """Lowercase + simple word-character split (no nltk)."""
    import re
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def lexical_diversity_tfidf(texts: list[str]) -> float:
    """Mean pairwise (1 - cosine_similarity) over TF-IDF vectors; higher = more diverse."""
    if not texts or len(texts) < 2:
        print("[diversity_metrics] lexical_diversity_tfidf: need >= 2 texts, returning 0.0")
        return 0.0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError as exc:
        raise ImportError(
            "[diversity_metrics] scikit-learn is required for lexical_diversity_tfidf. "
            "Install with: pip install scikit-learn"
        ) from exc

    cleaned = [t for t in texts if t and t.strip()]
    if len(cleaned) < 2:
        return 0.0

    try:
        vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", min_df=1)
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError:
        # All stop-words / empty vocab — fall back without stop-words
        vectorizer = TfidfVectorizer(lowercase=True, min_df=1)
        matrix = vectorizer.fit_transform(cleaned)

    sim = cosine_similarity(matrix)
    n = sim.shape[0]
    if n < 2:
        return 0.0
    # Mean of upper-triangle (excluding diagonal)
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1.0 - float(sim[i, j])
            count += 1
    return total / count if count else 0.0


def category_distribution(records: list[dict], key: str = "category") -> dict:
    """Return {category_name: count}; missing keys map to 'unknown'."""
    counts: dict[str, int] = {}
    for rec in records:
        cat = rec.get(key) or "unknown"
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def vocabulary_richness(texts: list[str]) -> dict:
    """Compute TTR + a rough MTLD over the concatenated token stream."""
    all_tokens: list[str] = []
    for t in texts:
        all_tokens.extend(_tokenize(t))

    total = len(all_tokens)
    unique = len(set(all_tokens))
    ttr = (unique / total) if total else 0.0

    # Rough MTLD: sliding TTR — count factors where TTR drops below 0.72.
    mtld_threshold = 0.72
    factors = 0
    types: set[str] = set()
    running = 0
    for tok in all_tokens:
        types.add(tok)
        running += 1
        if running > 0 and (len(types) / running) <= mtld_threshold:
            factors += 1
            types.clear()
            running = 0
    # Partial factor for the trailing window
    if running > 0:
        partial_ttr = len(types) / running if running else 1.0
        if partial_ttr < 1.0:
            partial = (1.0 - partial_ttr) / (1.0 - mtld_threshold)
            factors += max(0.0, min(1.0, partial))
    mtld = (total / factors) if factors else float(total)

    return {
        "ttr": float(ttr),
        "unique_tokens": int(unique),
        "total_tokens": int(total),
        "mtld": float(mtld),
    }


def length_distribution(records: list[dict], text_field: str = "answer") -> dict:
    """Compute character + word length stats over a text field."""
    chars: list[int] = []
    words: list[int] = []
    for rec in records:
        text = rec.get(text_field) or ""
        chars.append(len(text))
        words.append(len(_tokenize(text)))

    def _stats(xs: list[int]) -> tuple[float, int, int, float]:
        if not xs:
            return 0.0, 0, 0, 0.0
        mean = float(statistics.mean(xs))
        std = float(statistics.pstdev(xs)) if len(xs) > 1 else 0.0
        return mean, min(xs), max(xs), std

    c_mean, c_min, c_max, c_std = _stats(chars)
    w_mean, w_min, w_max, w_std = _stats(words)
    return {
        "mean_chars": c_mean,
        "min_chars": c_min,
        "max_chars": c_max,
        "std_chars": c_std,
        "mean_words": w_mean,
        "min_words": w_min,
        "max_words": w_max,
        "std_words": w_std,
    }


def _balance_score(counts: dict) -> float:
    """1 - normalized stddev of category counts; 1.0 = perfect balance."""
    if not counts:
        return 0.0
    values = list(counts.values())
    if len(values) < 2:
        return 1.0
    mean = statistics.mean(values)
    if mean == 0:
        return 0.0
    std = statistics.pstdev(values)
    # Normalize by mean; clamp to [0, 1].
    norm = std / mean
    return float(max(0.0, min(1.0, 1.0 - norm)))


def diversity_report(
    records: list[dict],
    question_field: str = "question",
    answer_field: str = "answer",
    category_field: str = "category",
) -> dict:
    """Build a one-shot diversity report and print a clean summary table."""
    n = len(records)
    print(f"[diversity_metrics] Building diversity report over {n} records...")

    questions = [r.get(question_field) or "" for r in records]
    answers = [r.get(answer_field) or "" for r in records]

    cat_dist = category_distribution(records, key=category_field)
    tfidf_q = lexical_diversity_tfidf(questions)
    tfidf_a = lexical_diversity_tfidf(answers)
    vocab_q = vocabulary_richness(questions)
    vocab_a = vocabulary_richness(answers)
    len_q = length_distribution(records, text_field=question_field)
    len_a = length_distribution(records, text_field=answer_field)
    balance = _balance_score(cat_dist)

    report = {
        "n_records": n,
        "category_distribution": cat_dist,
        "tfidf_diversity_questions": tfidf_q,
        "tfidf_diversity_answers": tfidf_a,
        "vocab_questions": vocab_q,
        "vocab_answers": vocab_a,
        "length_questions": len_q,
        "length_answers": len_a,
        "balance_score": balance,
    }

    # Pretty summary
    print("[diversity_metrics] -------- Diversity Report --------")
    print(f"[diversity_metrics] n_records                : {n}")
    print(f"[diversity_metrics] category_distribution    : {cat_dist}")
    print(f"[diversity_metrics] balance_score (0..1)     : {balance:.3f}")
    print(f"[diversity_metrics] tfidf_diversity_questions: {tfidf_q:.3f}")
    print(f"[diversity_metrics] tfidf_diversity_answers  : {tfidf_a:.3f}")
    print(
        f"[diversity_metrics] vocab_questions: ttr={vocab_q['ttr']:.3f} "
        f"unique={vocab_q['unique_tokens']} total={vocab_q['total_tokens']} "
        f"mtld={vocab_q['mtld']:.2f}"
    )
    print(
        f"[diversity_metrics] vocab_answers  : ttr={vocab_a['ttr']:.3f} "
        f"unique={vocab_a['unique_tokens']} total={vocab_a['total_tokens']} "
        f"mtld={vocab_a['mtld']:.2f}"
    )
    print(
        f"[diversity_metrics] length_questions (chars): mean={len_q['mean_chars']:.1f} "
        f"min={len_q['min_chars']} max={len_q['max_chars']} std={len_q['std_chars']:.1f}"
    )
    print(
        f"[diversity_metrics] length_answers   (chars): mean={len_a['mean_chars']:.1f} "
        f"min={len_a['min_chars']} max={len_a['max_chars']} std={len_a['std_chars']:.1f}"
    )
    print("[diversity_metrics] ----------------------------------")
    return report


def plot_diversity(report: dict, save_path: str = "outputs/diversity_plot.png") -> Optional[str]:
    """Render a 2x2 figure summarising the diversity report; returns save_path or None."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "[diversity_metrics] matplotlib is required for plot_diversity. "
            "Install with: pip install matplotlib"
        ) from exc

    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid")
    except ImportError:
        print("[diversity_metrics] seaborn not installed — falling back to plain matplotlib.")
        sns = None  # noqa: F841

    try:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        # 1. Category bar chart
        cat_dist = report.get("category_distribution", {}) or {"(empty)": 0}
        cats = list(cat_dist.keys())
        vals = list(cat_dist.values())
        axes[0, 0].bar(cats, vals, color="steelblue")
        axes[0, 0].set_title("Category Distribution")
        axes[0, 0].set_ylabel("count")
        axes[0, 0].tick_params(axis="x", rotation=20)

        # 2. Length histogram (answer chars) — synthesise a rough hist from stats.
        len_a = report.get("length_answers", {})
        mean_a = float(len_a.get("mean_chars", 0))
        std_a = float(len_a.get("std_chars", 0))
        min_a = float(len_a.get("min_chars", 0))
        max_a = float(len_a.get("max_chars", max(1, mean_a + 1)))
        axes[0, 1].bar(
            ["min", "mean-std", "mean", "mean+std", "max"],
            [min_a, max(min_a, mean_a - std_a), mean_a, mean_a + std_a, max_a],
            color="darkorange",
        )
        axes[0, 1].set_title("Answer Length (chars) — spread")
        axes[0, 1].set_ylabel("chars")

        # 3. TF-IDF diversity scores
        tfidf_q = float(report.get("tfidf_diversity_questions", 0.0))
        tfidf_a = float(report.get("tfidf_diversity_answers", 0.0))
        axes[1, 0].bar(["questions", "answers"], [tfidf_q, tfidf_a], color="seagreen")
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].set_title("TF-IDF Pairwise Diversity")
        axes[1, 0].set_ylabel("1 - cos_sim (higher = better)")

        # 4. Vocab TTR
        ttr_q = float((report.get("vocab_questions") or {}).get("ttr", 0.0))
        ttr_a = float((report.get("vocab_answers") or {}).get("ttr", 0.0))
        axes[1, 1].bar(["questions", "answers"], [ttr_q, ttr_a], color="purple")
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_title("Type-Token Ratio (TTR)")
        axes[1, 1].set_ylabel("unique / total")

        fig.suptitle(
            f"Diversity Report — n={report.get('n_records', 0)} "
            f"(balance={float(report.get('balance_score', 0)):.2f})"
        )
        fig.tight_layout()
        fig.savefig(save_path, dpi=120)
        plt.close(fig)
        print(f"[diversity_metrics] plot_diversity saved to {save_path}")
        return save_path
    except Exception as exc:
        print(f"[diversity_metrics] plot_diversity failed: {exc}")
        return None


def save_diversity_report(report: dict, path: str) -> None:
    """Save report dict to JSON, creating parent dirs as needed."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"[diversity_metrics] save_diversity_report wrote {path}")
