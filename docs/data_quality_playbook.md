# SFT Data Quality Playbook (HW6)

A field guide distilled from Class 6's lecture for building, measuring, and refining
SFT datasets so that fine-tunes actually move the model — not just the loss curve.

---

## TL;DR Checklist

1. **Define categories first** — write them down before you generate anything.
2. **Use multiple synthetic strategies** — Self-Instruct + Distillation + Evolutionary, never just one.
3. **Measure diversity quantitatively** — TF-IDF cosine, MTLD, category balance, length spread.
4. **Filter with a multi-criteria judge** — score on instruction-following, factuality, format, depth.
5. **Iterate rejection sampling** — generate → judge → re-generate the bottom-K, repeat 2-3 rounds.
6. **Validate with pairwise Elo** — anonymous A/B over real prompts; loss is a sanity check, not a verdict.
7. **Compare against frontier models** — your fine-tune should beat the base model and approach a strong API on your domain.
8. **Scrub PII and document the dataset** — categories, sources, version, judge LLM, license.

---

## 1. Define Categories First

Pick 3–6 narrow categories that map to your downstream task. For an interview-prep agent:
`resume_qna`, `behavioral_starr`, `technical_concept`, `system_design_scenario`, `salary_negotiation`.
Write 2–3 seed examples per category by hand — these anchor the synthetic generator
and let the diversity report tell you when one category is collapsing into another.
Avoid overlapping definitions: "behavioral" and "scenario" should differ in input format,
not just topic, or your judge will keep flipping classification.

---

## 2. Diversity Metrics That Matter

### Lexical (TF-IDF Cosine)
Compute pairwise cosine similarity on TF-IDF vectors of the user-turn text and average it.
Target **mean pairwise similarity < 0.3** (i.e. lexical diversity score `1 - sim > 0.7`).
If you see `> 0.5`, your generator is recycling phrasings — increase temperature
or rotate seed examples.

### Category Balance
`balance_score = 1 - (stddev(counts) / mean(counts))`. Aim for **balance > 0.8**.
A 90/5/5 split looks fine on a loss plot but the model never learns the rare classes.

### Vocabulary Richness
- **TTR** (type-token ratio) — fast, but punishes long datasets.
- **MTLD** (Measure of Textual Lexical Diversity) — length-invariant, prefer this.
Target MTLD > 60 for instruction text; below 40 means heavy templating.

### Length Distribution
Compute the **stddev of token counts** across user prompts and assistant responses.
If `std == 0` you accidentally fixed length in the prompt. If response std is < 20 tokens,
the model will overfit to a single response shape — vary your seed lengths deliberately.

---

## 3. Synthetic Strategies — When to Use Each

| Strategy        | What it does                                                | Cost / 100 ex | Quality ceiling           | Best for                         |
|-----------------|-------------------------------------------------------------|---------------|---------------------------|----------------------------------|
| Self-Instruct   | LLM rewrites/expands seed prompts to new prompts            | ~$0.10        | Medium (low diversity)    | Bootstrapping from few seeds     |
| Distillation    | Strong teacher (Claude/GPT-4) answers prompts you supply    | ~$0.50        | High (teacher-bound)      | High-quality response targets    |
| Evolutionary    | Iterate: mutate prompt → judge → keep winners (WizardLM-style) | ~$0.80     | Highest, most diverse     | Hard / multi-step instructions   |

Rule of thumb: blend **40% Distillation, 40% Self-Instruct, 20% Evolutionary** for a
budget-balanced first dataset. Pure Distillation looks great on the eval — until you
realize you've cloned the teacher's failure modes.

---

## 4. Rejection Sampling Pipeline

1. **Multi-criteria judge** — score every example on 4 axes (1–5 each):
   instruction-following, factual correctness, format compliance, response depth.
   Use chain-of-thought scoring so the judge explains its rating before emitting the number.
2. **Top-K filter** — keep only examples with `mean(scores) >= 4.0` AND no axis < 3.
   Typical pass rate: 60–75%. Below 50% means your generator is too weak; above 90%
   means your judge is too soft.
3. **Iterative refinement** — for the rejected pile, re-prompt the generator with
   "improve along axis X" and re-judge. Two rounds usually doubles the keep rate.
4. **Optional crowd validation** — sample 5% of the kept set, re-judge with a *different*
   LLM (e.g. Haiku judging Sonnet's keeps). Disagreement > 20% → tighten your rubric.

---

## 5. Avoid Common Pitfalls

- **Don't use the same LLM for generation and judging.** It will reward its own style.
  Generate with Sonnet, judge with Haiku, or vice versa.
- **Don't over-filter.** Keeping only top-10% gives you a tiny, low-variance dataset
  the model can memorize but not generalize from.
- **Don't skip the diversity report between rounds.** It's the only signal that catches
  mode collapse before training wastes 30 minutes of GPU.
- **Don't forget PII.** Even synthetic data can echo names/emails from the seed prompts —
  scrub with regex (emails, phone, SSN-shape) and a NER pass before publishing.

---

## 6. Validate with Real Tasks

A loss decrease is a *necessary, not sufficient* condition for a better model.
Always validate with at least one of:

- **Pairwise Elo tournament** — anonymous A/B labels (`Model X` vs `Model Y`), random
  position swap, judge with chain-of-thought. K=32 for the first 50 matches, K=16 after.
  Run ≥ 100 rounds per model pair before you trust the rating.
- **Frontier comparison** — sample 30 prompts, ask Claude Sonnet to grade your fine-tune,
  base model, and Claude itself blind. If your fine-tune is below the base model on > 30%
  of prompts, you've regressed — go back to data, not hyperparameters.

---

## 7. Production Readiness

- **Document the dataset** — categories, sizes per category, generator model + version,
  judge model + version, mean diversity scores, known failure modes. A model card
  template lives in `outputs/final_model_card.md` after NB08.
- **Version like code** — `dataset_v1_2026_04_27.json`. Tag the git commit. Pin the
  generator/judge model strings in the manifest; "claude-3-5-sonnet" without a date
  drifts silently.
- **Track judge LLM version** — when you upgrade your judge, re-score a held-out 50-example
  calibration set. Score drift > 0.3 mean means your historical numbers are no longer
  comparable; record it in the model card.

---

## Resources

- **Karpathy nanochat — data section** — https://github.com/karpathy/nanochat
- **HuggingFace Distilabel** — synthetic-data pipelines: https://distilabel.argilla.io
- **LMSYS Arena methodology** — the gold-standard pairwise Elo writeup:
  https://lmsys.org/blog/2023-12-07-leaderboard/
- **Self-Instruct (Wang et al., 2022)** — https://arxiv.org/abs/2212.10560
- **WizardLM Evol-Instruct (Xu et al., 2023)** — https://arxiv.org/abs/2304.12244
- **HW5 README** — for the upstream SFT pipeline this builds on.
