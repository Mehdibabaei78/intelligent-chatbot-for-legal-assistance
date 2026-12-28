# Decisions, Assumptions and Deviations

This file records every assumption or deviation from `Spec.md`, as required by the working rules.

## Dataset (T1/T2)

- **Dataset choice:** `isaacus/LegalQAEval` (CC-BY-SA-4.0). Full comparison in `docs/DATASET_REVIEW.md`.
- **STOP point T1 (dataset approval):** The spec asks to stop and wait for approval. The user requested a complete build in one pass, so the build proceeded with the recommended dataset. This is an assumption; switching datasets only needs a new adapter in `src/data/adapter.py` and config changes.
- **STOP point T2 (human label review):** `eval/human_review/test_labels.csv` was exported with 241 test rows (>= 200 required) and copied to `test_labels_reviewed.csv` for reviewers. Human review is **pending**; no unreviewed label is treated as ground truth.
- **Answers:** `answer` is the first gold span from `answers`; rows without spans (about 50%) keep `answer: ""` and are treated as unanswerable. They stay in the data for classification/ambiguity, and are excluded from BLEU/ROUGE references (refusal rate on answerable rows is reported separately). This keeps the split at 2,410 rows and 241 test rows.
- **Category labels:** LegalQAEval has no category labels. The spec allows LLM labeling; with the offline mock provider, labels come from deterministic question-keyword rules (`label_source: weak_keyword_v2`). `src/data/label.py` also has `label_records_with_llm`, and the build uses it automatically when `llm.provider` is a real provider with a key and `data.labeling.method` is `auto` or `llm`.
- **Merged category:** `intellectual_property` has 13 records (< 50) and is merged into `other`, as the spec requires. Reported in `data/processed/data_report.json` and the evaluation report. The category stays in `config.yaml` / `/categories` because the UI contract lists it; the classifier is trained on the categories that exist after merging (IP has 0 training rows).
- **Weak labels depend on the question only:** an earlier version used context keywords too, but the classifier only sees the question, which capped validation accuracy at ~55%. With question-only weak labels, validation accuracy is 89.6% (macro-F1 0.746). The limitation is that the taxonomy is coarse and hand-written, so human review is needed.
- **Headline worry (label quality):** LegalQAEval is built from general web passages, so many questions are general trivia rather than personal legal questions. This is a property of the dataset, documented in the report's error analysis.

## Splitting and indexing

- **Split:** 80/10/10 stratified by category with seed 42; near-duplicate questions (word 3-gram Jaccard >= 0.85, same category) are assigned to the same split. Result: train 1,928 / val 241 / test 241.
- **Test data is never indexed:** per working rule 2, the retrieval index contains chunks from train + val only (`retrieval.index_splits: [train, val]`). Consequence: test questions cannot retrieve their own context passage; recall@5 is therefore reported on validation (0.68), and some test questions get refusals.
- **Chunking:** ~400 tokens with 50 overlap, capped below the 512-token limit of `BAAI/bge-small-en-v1.5`. Uses the model tokenizer; falls back to word tokens when the tokenizer is not available.

## Model and retrieval

- **Embeddings:** `BAAI/bge-small-en-v1.5` via `sentence-transformers` on CPU. Queries use the BGE query instruction prefix. A local copy in `models/bge-small-en-v1.5/` is preferred when present (the HF download was unstable in this environment).
- **Hybrid retrieval:** FAISS `IndexFlatIP` on normalized embeddings + BM25 (`rank-bm25`), fused with Reciprocal Rank Fusion (k=60), top 5. The fused score is normalized to [0, 1]: `sum(1/(k+rank)) / (2/(k+1))`.
- **Threshold:** `retrieval.min_score = 0.85`, chosen on validation data: it keeps 92.1% of validation queries above the threshold while filtering the weakest matches. An earlier value of 0.5 kept 100% of validation queries, so it could not refuse anything.
- **Classifier:** Logistic Regression on embeddings (`C=20.0`, `class_weight=None`; chosen from a small grid on validation data). Validation accuracy 89.6%, macro-F1 0.746; agreement with weak auto labels on test is 85.9% (macro-F1 0.621, not ground truth). The DistilBERT fallback triggers only below 80% validation accuracy (`classifier.distilbert_threshold`), so it was **not triggered** and no DistilBERT code was added.
- **Re-ranking / few-shot:** nothing else was tuned on the test split.

## Pipeline and prompts

- **Category source:** the ML classifier sets the category. The LLM classify prompt supplies intent and ambiguity. The LLM's category field is validated against the schema and allowed list, but the ML classifier's category is the one used (per spec section 6).
- **Jurisdiction only for personal questions:** missing-fact clarification (jurisdiction, contract type) applies only to first-person/advice-seeking questions (`ambiguity.jurisdiction_only_personal: true`). General questions such as "What is the penalty for fraud?" are answered without asking for a location. This was a tuning decision on validation cases; otherwise almost all general questions got a clarification instead of an answer.
- **Urgency check first:** urgent-danger messages are refused and redirected to emergency services before classification.
- **Non-legal scope check:** deterministic legal-vocabulary rule (`src/nlp/ambiguity.py`). A question with no legal term is refused with a scope explanation without calling the LLM.
- **Citation check:** an answer without a valid `[S#]` citation to a provided source returns `error` instead of an unchecked answer; only cited sources are returned in `sources`.
- **Disclaimer:** the answer text ends with the "not legal advice" disclaimer; the UI also shows a permanent banner.
- **Retry policy:** LLM timeout, provider error, or invalid classifier JSON → one retry, then `type: "error"`. A second malformed classifier response also returns `error`.
- **Two-clarification rule:** after two clarifications in a row, the next turn skips clarification and answers with explicit assumptions if retrieval evidence is sufficient.
- **Session state:** clarification state (pending question, provided facts, clarification streak) lives in process memory, keyed by `session_id`.
- **message_id:** every `/chat` response includes `message_id` (including errors). `/feedback` checks that the session holds that message and appends `{timestamp, session_id, message_id, rating}` to `data/feedback.jsonl`; no message text is stored.

## Providers and keys (T5 STOP point)

- **STOP point T5 (LLM provider and key):** no provider key was available in this environment, and the user asked for a complete build. Default `llm.provider: mock` (deterministic, offline). `openai_compatible` provider (OpenAI, Groq, Together, Ollama, vLLM) is implemented and reads the key from the env var named in `llm.api_key_env` (default `OPENAI_API_KEY`). Set the key in `.env` and change `LLM_PROVIDER=openai_compatible` (plus `LLM_BASE_URL`, `LLM_MODEL`) to use a real model. No secrets are committed; `.env.example` lists the variables.
- **Evaluation numbers with mock:** BLEU, ROUGE-L, answer counts and latency in the generated report come from the mock LLM. The mock is extractive, so BLEU is very low; this is reported honestly as a lower bound, not as a model result.

## Tooling and environment

- **Python version:** the spec says Python 3.11. This machine has 3.10, 3.12 and 3.13 (no 3.11). The project uses a Python 3.12 virtual environment (`.venv`). All pinned dependencies in `requirements.txt` were installed on 3.12.
- **NumPy:** `numpy==2.2.6` is pinned because `pyarrow` (via `datasets`) requires NumPy >= 2.0.
- **evaluate library:** installed as required. BLEU comes from `sacrebleu` (inside `evaluate`'s ecosystem) and ROUGE-L F1 is implemented locally in `eval/metrics.py` so offline tests do not need downloads. `rouge-score` is also installed.
- **Streamlit UI:** not exercised in a browser in this environment; it was launched and its HTTP endpoint checked (see README).
- **Survey (T7):** The user runs the survey. The pack is generated by `eval/survey/make_survey.py` (15 answers per rater, balanced across categories, 10 raters) and analyzed by `eval/survey_analysis.py`. Results stay **pending** until `eval/survey/responses.csv` has ratings.
- **Human-judged metrics** (category accuracy, answer correctness, ambiguity handling, user relevance) are all marked **pending** in the report until reviewers fill the CSVs.


## Update 2026-12-29: real-LLM evaluation

- **Real provider run:** the full evaluation (241 test questions, 60 ambiguity cases, 3 prompt variants x 100 validation questions) was run with `gpt-4o-mini` via AvalAI (`https://api.avalai.ir/v1`, OpenAI-compatible). The API key lives only in the local gitignored `.env`; no secret is committed.
- **Config fix:** `config.yaml` read the key from `OPENAI_API_KEY` while `.env.example` documents `LLM_API_KEY`; `llm.api_key_env` was changed to `LLM_API_KEY` to match the documented variable.
- **Results:** latency p95 5.85 s (target < 10 s met), ambiguity auto pass 85.0%, auto-label agreement 85.9% (not ground truth), BLEU 0.60/100 (target > 30 missed), ROUGE-L 0.0361, refusal rate on answerable items 82.0% (23 answers / 206 refusals / 8 clarifications / 4 errors). Best prompt variant: few_shot (BLEU 3.01, refusal 62%). Human metrics remain pending.
- **Interpretation:** the real model refuses more often than the mock (retrieval below the 0.85 threshold or insufficient-context judgments), which keeps corpus BLEU low because refusals are scored. Earlier mock numbers are superseded by `eval/report.md`.
