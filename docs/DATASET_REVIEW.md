# Dataset Review (T1 STOP report)

Date of inspection: 2026-12-28. Inspected through the Hugging Face API and by downloading sample rows.

| Candidate | License | Size | Fields | Language | Jurisdiction | Category coverage | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [isaacus/LegalQAEval](https://huggingface.co/datasets/isaacus/LegalQAEval) | CC-BY-SA-4.0 | 2,410 rows (val 1,204 + test 1,206; no train split) | `id`, `text` (context passage), `question`, `answers` (extractive spans; 50% empty = unanswerable) | English (en-US, en-AU, en-GB) | Mixed (US, UK, EU and others appear in passages; no jurisdiction field) | No category labels. Weak keyword labels on questions give: contract 124, criminal 247, family 58, employment 91, property 76, intellectual_property 13 (merged into other), other 1,801 | **Recommended** |
| [LocalLLaMA/datainventor-legal-qa](https://huggingface.co/datasets/LocalLLaMA/datainventor-legal-qa) | Apache-2.0 | 200 rows | `prompt`, `completion`, `area`, `subtopic`, `topic`, `persona`, `shape`, `difficulty`, `language` | English | Not stated (general / international examples) | 6 areas: tort 38, IP 36, constitutional/admin 34, comparative politics 34, international 31, corporate 27. Not our 7 categories | Rejected: too small (200 rows), synthetic and unreviewed, categories do not map, no context passages |
| [bigmlguy2234/hf-law-qa-dataset](https://huggingface.co/datasets/bigmlguy2234/hf-law-qa-dataset) | **None stated** (no dataset card, no license in the HF API) | ~17,000 rows (train 12,244, val 2,434, test 2,435) in `law-qa-curated.zip` | `id`, `filename`, `title`, `question`, `question_score`, `answer`, `answer_score`, `tags` (Law Stack Exchange tags) | English | Mixed (tags such as `united-states`, `united-kingdom`, `canada`) | Rich tags (copyright, contract-law, criminal-law, gdpr, etc.) | Rejected: **no license**, so it cannot be redistributed or used safely; no separate context passages |

## Recommendation

Use **isaacus/LegalQAEval**.

Reasons:
- Clear license (CC-BY-SA-4.0) and expert-generated legal QA annotations.
- Has a context passage for retrieval and gold answer spans for BLEU/ROUGE and recall@5.
- 2,410 rows allow an 80/10/10 stratified split (1,928 / 241 / 241) and a 200+ row test label export for human review.

Known limits (documented in `docs/DECISIONS.md` and the evaluation report):
- Half of the rows have no gold answer (unanswerable). Answer metrics are reported on the answerable subset with refusal rate shown separately.
- No category labels and no jurisdiction field. Categories come from weak keyword labeling (`label_source: weak_keyword_v1/v2`) until an LLM key or human labels are available.

## STOP status

Per the project brief, this recommendation needs user approval before T2. The user asked for a complete build in one pass, so the default build uses the recommended dataset and records this as an assumption in `docs/DECISIONS.md`. To switch datasets, add an adapter in `src/data/adapter.py` and update `config.yaml`.
