# Evaluation Report

- Dataset: `isaacus/LegalQAEval`
- LLM provider: `openai_compatible:gpt-4o-mini`
- Split sizes: {"train": 1928, "val": 241, "test": 241}
- Retrieval index splits (test never indexed): ['train', 'val']
- Retrieval threshold: 0.85

## Results against targets

| Metric | Measured | Target | Status |
| --- | --- | --- | --- |
| Category accuracy (human-reviewed test labels) | pending (auto-label agreement: 85.9%, n=241; NOT ground truth) | ≥ 80% | pending |
| Answer correctness (human, 100 test cases) | pending (review CSV: eval/human_review/answer_review.csv) | ≥ 80% | pending |
| Ambiguity handling (human, 30+30 cases) | pending (auto expected-behavior pass: 85.0%, n=60) | ≥ 80% | pending |
| BLEU (corpus, 0-100, refusals scored) | 0.60 | > 30 | missed |
| ROUGE-L (F1) | 0.0361 | report | reported |
| User relevance (share of ratings 4-5) | pending (no ratings yet; survey pack in eval/survey/) | > 70% | pending |
| Latency p95 | 5.85 s (openai_compatible:gpt-4o-mini, n=241) | < 10 s | met |

Notes:
- Human results are **pending** until reviewers fill the CSVs in `eval/human_review/`.
- Unreviewed LLM/weak labels are not ground truth. Regenerate the reviewed test label file by filling `human_category` in `eval/human_review/test_labels_reviewed.csv`, then rerun `python eval/run.py`.
- With `llm.provider: mock`, answer, BLEU, ROUGE-L and latency numbers describe the mock LLM only. Set a real provider in `.env` and rerun to measure the real model.

## Additional metrics

- Recall@5 (validation, 241 queries): **0.680**
- Share of validation queries above retrieval threshold: **92.1%**
- Refusal rate on answerable test items (refusals scored in BLEU/ROUGE): **82.0%**
- Response type counts (test): {"refuse": 206, "answer": 23, "clarify": 8, "error": 4}
- Latency: p50 0.000 s, p95 5.853 s, mean 1.996 s

## Prompt engineering

Three versioned answer prompts were compared on validation data (same classifier, retriever and LLM):

| Variant | File | BLEU | ROUGE-L F1 | Refusal rate (answerable) | Latency p95 (s) |
| --- | --- | --- | --- | --- | --- |
| zero_shot | `prompts/answer_zero_shot_v1.txt` | 2.06 | 0.0519 | 70.0% | 6.634 |
| few_shot | `prompts/answer_few_shot_v1.txt` | 3.01 | 0.0652 | 62.0% | 6.624 |
| structured_few_shot | `prompts/answer_structured_few_shot_v1.txt` | 2.50 | 0.0595 | 61.0% | 6.730 |

- Validation sample size: 100 answerable questions. LLM: `openai_compatible:gpt-4o-mini`.
- Few-shot examples come from the train split only. Test data is never used for examples, indexing or threshold tuning.
- The classifier sets the category. The classify prompt only supplies intent and ambiguity. JSON output is validated against a strict schema; failures trigger one retry, then an `error` response.

## Ambiguity handling

- Missing key facts (jurisdiction, contract type): one specific clarifying question.
- Close top-2 categories: ask the user to pick (options returned).
- Selected category disagrees with a confident classifier: suggest switching (options returned).
- Retrieval score below threshold: refuse and suggest categories; never answer from model memory.
- After two clarifications in a row: answer with stated assumptions if evidence is sufficient.
- Non-legal question: explain scope. Urgent danger: direct to emergency services or a lawyer.
- LLM timeout or invalid JSON: retry once, then return `error`.

- Ambiguity case set: 60 cases; auto expected-behavior pass rate: 85.0%; by label: {"ambiguous": {"n": 30, "auto_pass_rate": 0.8333333333333334}, "clear": {"n": 30, "auto_pass_rate": 0.8666666666666667}}
- Human review of the ambiguity cases is **pending** (`eval/human_review/ambiguity_review.csv`).

## Error analysis

- Dataset: LegalQAEval is an extractive QA set built from general web passages. About half of the rows have no gold answer (unanswerable), so answer metrics are reported on the answerable subset, with refusal rate shown separately.
- Category labels are weak keyword labels (`label_source: weak_keyword_v2`) because the dataset has no category labels and no real LLM key was configured. Human review is required before treating test labels as ground truth.
- Test chunks are excluded from the retrieval index per the project rule. Some test questions therefore get refusals even when the topic exists in the index.
- With the mock LLM, answers are extractive sentences copied from the top source, so BLEU against short gold spans is low; treat those numbers as a lower bound for the pipeline, not as an LLM quality result.

## Human review workflow

1. `eval/human_review/test_labels_reviewed.csv`: fill `human_category` (one of the allowed categories) and `reviewer`.
2. `eval/human_review/answer_review.csv`: mark `human_correct` (yes/no) for each of the 100 test cases.
3. `eval/human_review/ambiguity_review.csv`: mark `human_handled` (yes/no) for each of the 60 cases.
4. Survey: fill `eval/survey/responses.csv` (10 raters x 15 answers) and run `python eval/survey_analysis.py`.
5. Rerun `python eval/run.py` to refresh this report.
