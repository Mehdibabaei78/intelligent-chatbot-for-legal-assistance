"""Run the full evaluation and write eval/report.md + eval/report.json.

Usage:
    python eval/run.py                 # full test-split evaluation with the configured LLM
    python eval/run.py --skip-e2e      # metrics that do not need the pipeline

What it measures (targets from config.yaml -> eval.targets):
- Category accuracy + macro-F1 on human-reviewed test labels (pending until reviewed),
  plus agreement with auto labels (reported as NOT ground truth).
- Answer correctness on 100 test cases: human judgment (pending) + export CSV.
- Ambiguity handling: 30 ambiguous + 30 clear cases (auto expected-behavior check,
  human review pending) + export CSV.
- BLEU (corpus, 0-100) and ROUGE-L against gold answers; refusals are scored.
- Recall@5 on validation (index = train+val; test is never indexed).
- Refusal rate and latency p95.
- Prompt comparison (zero-shot, few-shot, structured few-shot) on validation.
- User relevance from ratings (pending until ratings exist).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import (  # noqa: E402
    bleu_score,
    fmt_num,
    fmt_pct,
    latency_percentiles,
    recall_at_k,
    rouge_l_f1,
    share_good_ratings,
)
from src.chat.pipeline import ChatPipeline  # noqa: E402
from src.chat.sessions import SessionStore  # noqa: E402
from src.config import load_config, resolve_path  # noqa: E402
from src.data.adapter import Record  # noqa: E402
from src.llm.base import LLMError  # noqa: E402
from src.llm.factory import create_llm  # noqa: E402
from src.llm.prompts import load_prompt  # noqa: E402
from src.nlp.classifier import CategoryClassifier, evaluate_classifier  # noqa: E402
from src.retrieval.embed import get_embedder  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402

UNABLE_REF = "I cannot answer this from the provided sources."


def load_split(cfg: dict, split: str) -> list[dict]:
    path = resolve_path(cfg["data"]["splits_dir"], cfg) / f"{split}.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# --------------------------------------------------------------------- metrics
def eval_categories(cfg: dict, classifier: CategoryClassifier, test_rows: list[dict]) -> dict:
    review_cfg = cfg["data"]["human_review"]
    reviewed_path = resolve_path(review_cfg["test_labels_reviewed_csv"], cfg)
    auto_metrics = evaluate_classifier(classifier, test_rows)
    out = {
        "auto_label_agreement": {
            "note": "Agreement with auto (weak keyword) labels. NOT ground truth.",
            "n": auto_metrics["n"],
            "accuracy": auto_metrics["accuracy"],
            "macro_f1": auto_metrics["macro_f1"],
        },
        "human_reviewed": {"status": "pending", "n_reviewed": 0, "accuracy": None, "macro_f1": None},
    }
    if reviewed_path.exists():
        reviewed = []
        with open(reviewed_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                human = (row.get("human_category") or "").strip()
                if not human:
                    continue
                if human not in cfg["data"]["categories"]:
                    continue
                reviewed.append(
                    {"question": row["question"], "category": human, "record_id": row.get("record_id", "")}
                )
        if reviewed:
            human_metrics = evaluate_classifier(classifier, reviewed)
            out["human_reviewed"] = {
                "status": "done",
                "n_reviewed": len(reviewed),
                "accuracy": human_metrics["accuracy"],
                "macro_f1": human_metrics["macro_f1"],
                "per_class": human_metrics["per_class"],
                "confusion": human_metrics["confusion"],
            }
    return out


def eval_retrieval(cfg: dict, retriever: HybridRetriever, val_rows: list[dict]) -> dict:
    """Recall@5 on validation queries (gold = the record the question came from)."""
    gold_ids, results = [], []
    for row in val_rows:
        hits = retriever.search(row["question"], top_k=int(cfg["retrieval"]["top_k"]))
        gold_ids.append([row["id"]])
        results.append({"record_ids": [h["record_id"] for h in hits]})
    r5 = recall_at_k(gold_ids, results, k=5)
    best_scores = [
        (retriever.search(row["question"], top_k=1) or [{"score": 0.0}])[0]["score"] for row in val_rows
    ]
    scores_sorted = sorted(best_scores)
    min_score = float(cfg["retrieval"]["min_score"])
    above = sum(1 for s in scores_sorted if s >= min_score)
    return {
        "n_val_queries": len(val_rows),
        "recall_at_5": r5,
        "min_score_threshold": min_score,
        "threshold_keeps_share": above / len(scores_sorted) if scores_sorted else None,
        "best_score_percentiles": {
            "p10": scores_sorted[int(0.10 * (len(scores_sorted) - 1))] if scores_sorted else None,
            "p50": scores_sorted[len(scores_sorted) // 2] if scores_sorted else None,
            "p90": scores_sorted[int(0.90 * (len(scores_sorted) - 1))] if scores_sorted else None,
        },
    }


def run_pipeline_on(cfg: dict, pipeline: ChatPipeline, rows: list[dict], session_prefix: str) -> list[dict]:
    outputs: list[dict] = []
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        try:
            res = pipeline.handle(f"{session_prefix}-{i}", row["question"], None)
            payload = res.to_dict()
        except Exception as exc:  # keep the evaluation running
            payload = {
                "type": "error",
                "text": f"pipeline exception: {type(exc).__name__}",
                "category": None,
                "confidence": 0.0,
                "options": [],
                "sources": [],
                "message_id": "",
            }
        latency = time.perf_counter() - t0
        payload["latency_seconds"] = latency
        payload["record_id"] = row["id"]
        outputs.append(payload)
    return outputs


def score_answers(rows: list[dict], outputs: list[dict]) -> dict:
    """BLEU + ROUGE-L vs gold answers; refusals are scored, not dropped."""
    answerable = [(r, o) for r, o in zip(rows, outputs) if (r.get("answer") or "").strip()]
    if not answerable:
        return {"n_with_gold": 0, "bleu": None, "rouge_l_f1": None, "refusal_rate_answerable": None}
    refs = [(r.get("gold_answers") or [r["answer"]])[0] for r, _ in answerable]
    preds = [o["text"] for _, o in answerable]
    rouge = sum(rouge_l_f1(p, (r.get("gold_answers") or [r["answer"]])) for (r, _), p in zip(answerable, preds)) / len(preds)
    refusal_rate = sum(1 for _, o in answerable if o["type"] in ("refuse", "error")) / len(answerable)
    return {
        "n_with_gold": len(answerable),
        "bleu": bleu_score(refs, preds),
        "rouge_l_f1": rouge,
        "refusal_rate_answerable": refusal_rate,
    }


def export_answer_review(cfg: dict, rows: list[dict], outputs: list[dict]) -> int:
    """Export 100 test cases with gold answers for human correctness judgment."""
    sample_size = int(cfg["eval"].get("metrics_sample", 100))
    pairs = [(r, o) for r, o in zip(rows, outputs) if (r.get("answer") or "").strip()][:sample_size]
    path = resolve_path(cfg["eval"]["answer_review_csv"], cfg)
    write_csv(
        path,
        [
            {
                "record_id": r["id"],
                "question": r["question"],
                "auto_category": r["category"],
                "gold_answer": r["answer"],
                "system_type": o["type"],
                "system_answer": o["text"],
                "source_ids": ",".join(s["id"] for s in o.get("sources", [])),
                "human_correct": "",
                "reviewer": "",
                "notes": "",
            }
            for r, o in pairs
        ],
        [
            "record_id", "question", "auto_category", "gold_answer", "system_type",
            "system_answer", "source_ids", "human_correct", "reviewer", "notes",
        ],
    )
    return len(pairs)


def eval_ambiguity(cfg: dict, make_pipeline, pipeline: ChatPipeline) -> dict:
    path = resolve_path(cfg["eval"]["ambiguity_cases_path"], cfg)
    cases = load_jsonl(path)
    if not cases:
        return {"status": "missing_cases", "n": 0}
    rows = []
    for i, case in enumerate(cases):
        res = pipeline.handle(f"amb-{i}", case["question"], case.get("category"))
        expected = set(case["expected_types"])
        ok = res.type in expected
        rows.append(
            {
                "case_id": case.get("id", f"case-{i}"),
                "label": case["label"],  # ambiguous | clear
                "question": case["question"],
                "category": case.get("category", ""),
                "expected_types": "|".join(case["expected_types"]),
                "system_type": res.type,
                "system_text": res.text,
                "auto_pass": ok,
                "human_handled": "",
                "reviewer": "",
                "notes": "",
            }
        )
    n = len(rows)
    by_label = {}
    for label in ("ambiguous", "clear"):
        sub = [r for r in rows if r["label"] == label]
        by_label[label] = {
            "n": len(sub),
            "auto_pass_rate": (sum(1 for r in sub if r["auto_pass"]) / len(sub)) if sub else None,
        }
    review_path = resolve_path(cfg["eval"]["ambiguity_review_csv"], cfg)
    write_csv(
        review_path,
        rows,
        [
            "case_id", "label", "question", "category", "expected_types", "system_type",
            "system_text", "auto_pass", "human_handled", "reviewer", "notes",
        ],
    )
    # Human-reviewed result if the CSV has been filled in.
    human_done = 0
    human_pass = 0
    if review_path.exists():
        with open(review_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                h = (row.get("human_handled") or "").strip().lower()
                if h in ("yes", "no", "y", "n", "1", "0", "true", "false"):
                    human_done += 1
                    if h in ("yes", "y", "1", "true"):
                        human_pass += 1
    return {
        "status": "done" if human_done == n and n > 0 else "pending_human_review",
        "n": n,
        "by_label": by_label,
        "auto_pass_rate": sum(1 for r in rows if r["auto_pass"]) / n,
        "human_reviewed": {"n_reviewed": human_done, "pass_rate": (human_pass / human_done) if human_done else None},
    }


def compare_prompts(cfg: dict, pipeline: ChatPipeline, val_rows: list[dict], llm_name: str) -> dict:
    """Compare zero-shot, few-shot and structured few-shot answer prompts on validation."""
    sample_n = int(cfg["eval"].get("prompt_compare_val_sample", 100))
    answerable = [r for r in val_rows if (r.get("answer") or "").strip()][:sample_n]
    variants = {
        "zero_shot": cfg["prompts"]["answer_zero_shot"],
        "few_shot": cfg["prompts"]["answer_few_shot"],
        "structured_few_shot": cfg["prompts"]["answer_structured_few_shot"],
    }
    results: dict = {"n_val_sample": len(answerable), "llm": llm_name, "variants": {}}
    original_prompt = pipeline.answer_prompt
    for name, prompt_path in variants.items():
        pipeline.answer_prompt = load_prompt(resolve_path(prompt_path, cfg))
        rows = []
        for i, r in enumerate(answerable):
            t0 = time.perf_counter()
            res = pipeline.handle(f"pc-{name}-{i}", r["question"], None)
            rows.append({"type": res.type, "text": res.text, "latency_seconds": time.perf_counter() - t0})
        scored = score_answers(answerable, rows)
        lat = latency_percentiles([x["latency_seconds"] for x in rows])
        results["variants"][name] = {
            "prompt_path": prompt_path,
            "bleu": scored["bleu"],
            "rouge_l_f1": scored["rouge_l_f1"],
            "refusal_rate_answerable": scored["refusal_rate_answerable"],
            "latency_p95_seconds": lat["p95"],
            "types": dict(Counter(x["type"] for x in rows)),
        }
    pipeline.answer_prompt = original_prompt
    return results


def eval_relevance(cfg: dict) -> dict:
    fb_path = resolve_path(cfg["eval"]["feedback_path"], cfg)
    ratings = []
    if fb_path.exists():
        for line in fb_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    ratings.append(int(json.loads(line)["rating"]))
                except Exception:
                    continue
    share = share_good_ratings(ratings)
    return {
        "status": "done" if ratings else "pending",
        "n_ratings": len(ratings),
        "share_4_or_5": share,
        "note": "App ratings from data/feedback.jsonl. Survey results are separate (eval/survey/).",
    }


# --------------------------------------------------------------------- report
def _target_row(metric: str, measured: str, target: str, status: str) -> str:
    return f"| {metric} | {measured} | {target} | {status} |"


def write_report(cfg: dict, results: dict) -> tuple[Path, Path]:
    targets = cfg["eval"]["targets"]
    cat = results.get("category", {})
    human = cat.get("human_reviewed", {})
    auto = cat.get("auto_label_agreement", {})
    ans = results.get("answer_metrics", {})
    amb = results.get("ambiguity", {})
    rel = results.get("relevance", {})
    lat = results.get("latency", {})
    rows = []

    if human.get("status") == "done":
        acc = human["accuracy"]
        status = "met" if acc >= targets["category_accuracy"] else "missed"
        rows.append(_target_row("Category accuracy (human-reviewed test labels)", f"{fmt_pct(acc)} (n={human['n_reviewed']}, macro-F1 {fmt_num(human['macro_f1'])})", f"≥ {fmt_pct(targets['category_accuracy'], 0)}", status))
    else:
        rows.append(_target_row("Category accuracy (human-reviewed test labels)", f"pending (auto-label agreement: {fmt_pct(auto.get('accuracy'))}, n={auto.get('n')}; NOT ground truth)", f"≥ {fmt_pct(targets['category_accuracy'], 0)}", "pending"))

    if results.get("human_answer_correctness") is not None:
        ac = results["human_answer_correctness"]
        rows.append(_target_row("Answer correctness (human, 100 test cases)", fmt_pct(ac), f"≥ {fmt_pct(targets['answer_correctness'], 0)}", "met" if ac >= targets["answer_correctness"] else "missed"))
    else:
        rows.append(_target_row("Answer correctness (human, 100 test cases)", "pending (review CSV: eval/human_review/answer_review.csv)", f"≥ {fmt_pct(targets['answer_correctness'], 0)}", "pending"))

    if amb.get("status") == "done":
        ar = amb["human_reviewed"]["pass_rate"]
        rows.append(_target_row("Ambiguity handling (human, 30+30 cases)", fmt_pct(ar), f"≥ {fmt_pct(targets['ambiguity_handling'], 0)}", "met" if ar is not None and ar >= targets["ambiguity_handling"] else "missed"))
    elif amb.get("n"):
        rows.append(_target_row("Ambiguity handling (human, 30+30 cases)", f"pending (auto expected-behavior pass: {fmt_pct(amb.get('auto_pass_rate'))}, n={amb.get('n')})", f"≥ {fmt_pct(targets['ambiguity_handling'], 0)}", "pending"))
    else:
        rows.append(_target_row("Ambiguity handling (human, 30+30 cases)", "pending", f"≥ {fmt_pct(targets['ambiguity_handling'], 0)}", "pending"))

    if ans.get("bleu") is not None:
        rows.append(_target_row("BLEU (corpus, 0-100, refusals scored)", fmt_num(ans["bleu"]), f"> {targets['bleu']:.0f}", "met" if ans["bleu"] > targets["bleu"] else "missed"))
    else:
        rows.append(_target_row("BLEU (corpus, 0-100, refusals scored)", "pending", f"> {targets['bleu']:.0f}", "pending"))
    rows.append(_target_row("ROUGE-L (F1)", fmt_num(ans.get("rouge_l_f1"), 4) if ans.get("rouge_l_f1") is not None else "pending", "report", "reported"))
    if rel.get("share_4_or_5") is not None:
        rows.append(_target_row("User relevance (share of ratings 4-5)", f"{fmt_pct(rel['share_4_or_5'])} (n={rel['n_ratings']})", f"> {fmt_pct(targets['user_relevance'], 0)}", "met" if rel["share_4_or_5"] > targets["user_relevance"] else "missed"))
    else:
        rows.append(_target_row("User relevance (share of ratings 4-5)", "pending (no ratings yet; survey pack in eval/survey/)", f"> {fmt_pct(targets['user_relevance'], 0)}", "pending"))
    p95 = lat.get("p95")
    rows.append(_target_row("Latency p95", f"{fmt_num(p95)} s ({results.get('llm', 'n/a')}, n={lat.get('n', 0)})" if p95 is not None else "pending", f"< {targets['latency_p95_seconds']:.0f} s", "met" if p95 is not None and p95 < targets["latency_p95_seconds"] else ("missed" if p95 is not None else "pending")))

    retr = results.get("retrieval", {})
    prompt_cmp = results.get("prompt_comparison", {})
    split = results.get("split_summary", {})
    llm_name = results.get("llm", "n/a")
    lines = [
        "# Evaluation Report",
        "",
        f"- Dataset: `{cfg['data']['dataset_id']}`",
        f"- LLM provider: `{llm_name}`",
        f"- Split sizes: {json.dumps(split.get('totals', {}))}",
        f"- Retrieval index splits (test never indexed): {cfg['retrieval'].get('index_splits')}",
        f"- Retrieval threshold: {cfg['retrieval']['min_score']}",
        "",
        "## Results against targets",
        "",
        "| Metric | Measured | Target | Status |",
        "| --- | --- | --- | --- |",
        *rows,
        "",
        "Notes:",
        "- Human results are **pending** until reviewers fill the CSVs in `eval/human_review/`.",
        "- Unreviewed LLM/weak labels are not ground truth. Regenerate the reviewed test label file by filling `human_category` in `eval/human_review/test_labels_reviewed.csv`, then rerun `python eval/run.py`.",
        "- With `llm.provider: mock`, answer, BLEU, ROUGE-L and latency numbers describe the mock LLM only. Set a real provider in `.env` and rerun to measure the real model.",
        "",
        "## Additional metrics",
        "",
        f"- Recall@5 (validation, {retr.get('n_val_queries', 0)} queries): **{fmt_num(retr.get('recall_at_5'), 3)}**",
        f"- Share of validation queries above retrieval threshold: **{fmt_pct(retr.get('threshold_keeps_share'))}**",
        f"- Refusal rate on answerable test items (refusals scored in BLEU/ROUGE): **{fmt_pct((ans.get('refusal_rate_answerable')))}**",
        f"- Response type counts (test): {json.dumps(results.get('response_types', {}))}",
        f"- Latency: p50 {fmt_num(lat.get('p50'), 3)} s, p95 {fmt_num(lat.get('p95'), 3)} s, mean {fmt_num(lat.get('mean'), 3)} s",
        "",
        "## Prompt engineering",
        "",
        "Three versioned answer prompts were compared on validation data (same classifier, retriever and LLM):",
        "",
        "| Variant | File | BLEU | ROUGE-L F1 | Refusal rate (answerable) | Latency p95 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, v in (prompt_cmp.get("variants") or {}).items():
        lines.append(
            f"| {name} | `{v['prompt_path']}` | {fmt_num(v['bleu'])} | {fmt_num(v['rouge_l_f1'], 4)} | {fmt_pct(v['refusal_rate_answerable'])} | {fmt_num(v['latency_p95_seconds'], 3)} |"
        )
    if not prompt_cmp.get("variants"):
        lines.append("| (not run) | - | - | - | - | - |")
    lines += [
        "",
        f"- Validation sample size: {prompt_cmp.get('n_val_sample', 0)} answerable questions. LLM: `{llm_name}`.",
        "- Few-shot examples come from the train split only. Test data is never used for examples, indexing or threshold tuning.",
        "- The classifier sets the category. The classify prompt only supplies intent and ambiguity. JSON output is validated against a strict schema; failures trigger one retry, then an `error` response.",
        "",
        "## Ambiguity handling",
        "",
        "- Missing key facts (jurisdiction, contract type): one specific clarifying question.",
        "- Close top-2 categories: ask the user to pick (options returned).",
        "- Selected category disagrees with a confident classifier: suggest switching (options returned).",
        "- Retrieval score below threshold: refuse and suggest categories; never answer from model memory.",
        "- After two clarifications in a row: answer with stated assumptions if evidence is sufficient.",
        "- Non-legal question: explain scope. Urgent danger: direct to emergency services or a lawyer.",
        "- LLM timeout or invalid JSON: retry once, then return `error`.",
        "",
        f"- Ambiguity case set: {amb.get('n', 0)} cases; auto expected-behavior pass rate: {fmt_pct(amb.get('auto_pass_rate'))}; by label: {json.dumps(amb.get('by_label', {}))}",
        "- Human review of the ambiguity cases is **pending** (`eval/human_review/ambiguity_review.csv`).",
        "",
        "## Error analysis",
        "",
        "- Dataset: LegalQAEval is an extractive QA set built from general web passages. About half of the rows have no gold answer (unanswerable), so answer metrics are reported on the answerable subset, with refusal rate shown separately.",
        "- Category labels are weak keyword labels (`label_source: weak_keyword_v2`) because the dataset has no category labels and no real LLM key was configured. Human review is required before treating test labels as ground truth.",
        "- Test chunks are excluded from the retrieval index per the project rule. Some test questions therefore get refusals even when the topic exists in the index.",
        "- With the mock LLM, answers are extractive sentences copied from the top source, so BLEU against short gold spans is low; treat those numbers as a lower bound for the pipeline, not as an LLM quality result.",
        "",
        "## Human review workflow",
        "",
        "1. `eval/human_review/test_labels_reviewed.csv`: fill `human_category` (one of the allowed categories) and `reviewer`.",
        "2. `eval/human_review/answer_review.csv`: mark `human_correct` (yes/no) for each of the 100 test cases.",
        "3. `eval/human_review/ambiguity_review.csv`: mark `human_handled` (yes/no) for each of the 60 cases.",
        "4. Survey: fill `eval/survey/responses.csv` (10 raters x 15 answers) and run `python eval/survey_analysis.py`.",
        "5. Rerun `python eval/run.py` to refresh this report.",
        "",
    ]
    report_md = resolve_path(cfg["eval"]["report_md"], cfg)
    report_json = resolve_path(cfg["eval"]["report_json"], cfg)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines), encoding="utf-8")
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return report_md, report_json


# --------------------------------------------------------------------- main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run evaluation and write the report.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-e2e", action="store_true", help="Skip pipeline runs (answer/metrics pending).")
    parser.add_argument("--skip-prompts", action="store_true", help="Skip prompt comparison.")
    parser.add_argument("--skip-ambiguity", action="store_true", help="Skip ambiguity case runs.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    test_rows = load_split(cfg, "test")
    val_rows = load_split(cfg, "val")
    all_rows = load_split(cfg, "train") + val_rows + test_rows
    embedder = get_embedder(cfg)
    classifier = CategoryClassifier.load(resolve_path(cfg["classifier"]["model_path"], cfg), embedder)
    retriever = HybridRetriever.load(embedder, resolve_path(cfg["retrieval"]["index_dir"], cfg), cfg)
    from src.data.split import split_summary

    results: dict = {
        "dataset_id": cfg["data"]["dataset_id"],
        "split_summary": split_summary(all_rows),
        "category": eval_categories(cfg, classifier, test_rows),
        "retrieval": eval_retrieval(cfg, retriever, val_rows),
        "relevance": eval_relevance(cfg),
    }

    pipeline = None
    llm_name = "skipped"
    if not args.skip_e2e:
        llm = create_llm(cfg)
        llm_name = getattr(llm, "name", cfg["llm"]["provider"])
        store = SessionStore(feedback_path=None)  # evaluation must not write sample feedback
        pipeline = ChatPipeline(cfg, classifier, retriever, llm, store)
        print(f"[eval] running test split ({len(test_rows)} questions) with LLM={llm_name} ...")
        outputs = run_pipeline_on(cfg, pipeline, test_rows, "test")
        results["answer_metrics"] = score_answers(test_rows, outputs)
        results["response_types"] = dict(Counter(o["type"] for o in outputs))
        results["latency"] = latency_percentiles([o["latency_seconds"] for o in outputs])
        results["n_answer_review_rows"] = export_answer_review(cfg, test_rows, outputs)
        outputs_dir = resolve_path(cfg["eval"]["outputs_dir"], cfg)
        write_jsonl(outputs_dir / "test_outputs.jsonl", outputs)
        print(f"[eval] BLEU={results['answer_metrics']['bleu']}, ROUGE-L={results['answer_metrics']['rouge_l_f1']}")
    results["llm"] = llm_name

    if pipeline is not None and not args.skip_ambiguity:
        print("[eval] running ambiguity cases ...")
        results["ambiguity"] = eval_ambiguity(cfg, None, pipeline)
    if pipeline is not None and not args.skip_prompts:
        print("[eval] comparing prompt variants on validation ...")
        results["prompt_comparison"] = compare_prompts(cfg, pipeline, val_rows, llm_name)

    report_md, report_json = write_report(cfg, results)
    print(f"[eval] wrote {report_md} and {report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
