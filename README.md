# Investigating Semantic Drift in Multi-Step Machine Translation Across Languages

How much meaning survives when a passage is translated back and forth 15 times? This repository contains the English passages, translation outputs, semantic ratings and analysis code for the study. You can reproduce the figures and round 15 ANOVA offline. Start with [Figure 1](results/figure_1.png) for mean drift and [Figure 2](results/figure_2.png) for marked drift.

## Reproduce the paper

From the repository root, use Python 3.11–3.13 and a fresh virtual environment. Install the dependencies once, then run the analysis with assertions enabled.

```sh
python -m pip install -r requirements.txt
python scripts/analyze.py
```

The script validates IDs, source coverage, score consistency and exclusions. It overwrites the four files in [results](results) and prints the matched sample size and condition means. No account or API key is needed. Figure lettering may differ across systems because the plotting code uses locally available fonts.

| Model | Generated | Excluded | Retained | Mean drift | Marked drift |
|---|---:|---:|---:|---:|---:|
| Gemini 4 Hydrogen | 5,400 | 32 | 5,368 | 0.085 | 0.22% |
| NLLB (facebook/nllb-200-distilled-600M) | 5,400 | 0 | 5,400 | 3.118 | 92.69% |
| Doubao-Seed-2.1 | 5,400 | 369 | 5,031 | 0.381 | 4.95% |
| DeepSeek-V4.1-Flash | 5,400 | 0 | 5,400 | 0.383 | 6.19% |

These summaries pool retained records across all rounds and paths. The paper reports 21,199 retained records out of 21,600.

## Read the data

All files use UTF-8. The corpus has 40 passages each from literature (B), historical news (N) and official documents (O). Each model followed three separate paths. A goes through Chinese, B through German and C through Japanese. Every round begins and ends in English. The first round uses the original passage. Each subsequent round uses the previous English output.

- [corpus.csv](data/corpus.csv) gives the 120 reference passages, titles, source URLs, locations, word counts and source notes. Some metadata and review explanations are in Chinese.
- [sources_by_model.csv](data/sources_by_model.csv) preserves the exact source strings used in the analysis. Join on both model and passage_id. Avoid trimming whitespace or normalizing Unicode before matching.
- [Gemini](data/Gemini.jsonl), [NLLB](data/NLLB.jsonl), [Doubao](data/Doubao.jsonl) and [DeepSeek](data/DeepSeek.jsonl) contain one JSON object per line. Each record includes its model, passage_id, path, round, intermediate translation, English back_translation, scores, reason and excluded flag. Gemini's intermediate texts were unavailable and are null. The release ID DeepSeek-B20-C-02 denotes passage B20 translated through Japanese in round 2.
- [review.csv](data/review.csv) lists review decisions, including retained Gemini cases. The matching_passage_id field identifies another passage where available. An excluded value of 1 denotes a confirmed mismatch. The full JSONL files retain these rows for audit. The review log covers Gemini and Doubao. High scores alone do not trigger exclusion.

The evaluator received the original English passage and one English back-translation per request. The five-point semantic_equivalence_score ranges from 1 (substantially different) to 5 (fully preserved). The semantic_drift_score equals 5 minus that score. Marked drift means a drift score of 2 or higher. Each score compares a round with the original, so it does not measure change from the preceding round.

## Analysis outputs

[Round statistics](results/round_statistics.csv) use all retained records in each condition. The All rows pool paths by record count. The drift_ge_2_rate column is a proportion between 0 and 1. Round 0 is a graphical baseline only. Both figures use a broken vertical axis.

[Round 15 ANOVA](results/round15_anova.csv) treats model and path as within-passage factors. Of 120 IDs, 100 had exactly matching source strings across all models. Of those, 56 had retained round 15 scores in all 12 conditions. The script uses orthonormal contrasts, Greenhouse–Geisser corrections and partial eta squared. It checks an upper bound on each F-test tail probability to report p < .001 for these data. This check is specific to the published dataset.

## Optional scoring

The original spreadsheet scoring programs are in [scripts/scoring](scripts/scoring). The strict Chinese prompt, request construction and score validation are in [score_translations_fast.py](scripts/scoring/score_translations_fast.py). The original workbook layout is unnecessary for the release adapter. To select the first five records without sending requests, run

```sh
python scripts/scoring/rescore.py DeepSeek --limit 5
```

Adding the --send flag transmits the selected text pairs to a provider and may incur charges. Use a trusted HTTPS Chat Completions endpoint. Supply LLM_API_BASE (including the provider's version path), LLM_JUDGE_MODEL and LLM_API_KEY through a private process environment or secret manager. Never paste credentials into a file or commit local results. The adapter includes excluded records in file order and resumes by record ID under local/. It leaves published ratings unchanged.

The archived scores are the basis for reproduction. The exact evaluator deployment was not confirmed from the files. A fresh evaluation may differ. The original translation-generation scripts were unavailable. The release starts from the saved translation outputs. The zero mean for Doubao in round 1 is preserved as recorded. Its cause remains unconfirmed.

## Sources and reuse

The literary passages come from Standard Ebooks, the historical New York Times reports from English Wikisource and the presidential messages from Federal Deskbook. Consult the individual links and provenance notes in the corpus before reuse. No blanket license is asserted over third-party source texts or model outputs. When citing the data, include the paper title and the repository release or commit used.
