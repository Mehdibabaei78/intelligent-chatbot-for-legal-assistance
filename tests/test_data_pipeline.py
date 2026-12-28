"""Data pipeline tests: config, cleaning, adapter, chunking, labeling, splitting."""
from __future__ import annotations

import collections

import pytest

from src.config import load_config, resolve_path
from src.data.adapter import normalize_record
from src.data.build_dataset import clean_records
from src.data.chunk import chunk_text
from src.data.clean import clean_text, sanitize_user_input, strip_html
from src.data.label import merge_small_categories, weak_label
from src.data.split import assign_splits, near_duplicate_groups, split_summary
from src.llm.prompts import load_prompt


# ---------------------------------------------------------------- config
def test_config_loads_required_sections():
    cfg = load_config()
    for section in ("data", "retrieval", "classifier", "ambiguity", "llm", "prompts", "api", "eval"):
        assert section in cfg
    assert cfg["data"]["categories"] == [
        "contract", "criminal", "intellectual_property", "family", "employment", "property", "other",
    ]
    assert cfg["retrieval"]["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert cfg["llm"]["max_retries"] == 1
    assert 0 < cfg["retrieval"]["min_score"] < 1
    assert 0 < cfg["classifier"]["confident_threshold"] < 1
    assert cfg["ambiguity"]["max_clarifications"] == 2


def test_config_prompt_files_exist():
    cfg = load_config()
    for key in ("classify", "answer", "answer_zero_shot", "answer_few_shot", "answer_structured_few_shot"):
        assert resolve_path(cfg["prompts"][key], cfg).exists(), key


# ---------------------------------------------------------------- cleaning
def test_strip_html_and_clean_text():
    raw = "<p>Hello&nbsp;<b>World</b></p><script>alert(1)</script>  extra\t text "
    assert strip_html(raw).strip().startswith("Hello")
    assert "alert" not in clean_text(raw)
    assert clean_text(raw) == "Hello World extra text"


def test_sanitize_user_input_caps_length():
    assert sanitize_user_input("  hi  ", 10) == "hi"
    assert len(sanitize_user_input("a" * 50, 10)) == 10
    assert sanitize_user_input("<b>x</b>", 100) == "x"


def test_clean_records_drops_empty_and_duplicates():
    rows = [
        {"question": "What is a contract?", "context": "A contract is ..."},
        {"question": "what is a contract?", "context": "duplicate"},
        {"question": "", "context": "no question"},
        {"question": "No context", "context": ""},
    ]
    kept, report = clean_records(rows)
    assert len(kept) == 1
    assert report["dropped_duplicate"] == 1
    assert report["dropped_empty"] == 2


# ---------------------------------------------------------------- adapter
def test_normalize_record_fields():
    raw = {
        "id": "abc/1",
        "text": "<p>A lease is a contract between a landlord and a tenant.</p>",
        "question": "What is a lease?",
        "answers": [{"text": "A lease is a contract", "start": 0, "end": 10}],
    }
    rec = normalize_record(raw, source="isaacus/LegalQAEval/val")
    d = rec.to_dict()
    for field in ("id", "question", "answer", "context", "category", "source"):
        assert field in d
    assert d["answer"] == "A lease is a contract"
    assert d["gold_answers"] == ["A lease is a contract"]
    assert "<p>" not in d["context"]
    assert d["source"] == "isaacus/LegalQAEval/val"
    assert d["category"] == "other"  # labeled later
    assert d["label_source"] == ""


def test_normalize_record_without_answer():
    raw = {"id": "x", "text": "Some legal passage.", "question": "Is this legal?", "answers": []}
    rec = normalize_record(raw, source="s")
    assert rec.answer == ""
    assert rec.gold_answers == []


def test_normalize_record_rejects_empty():
    assert normalize_record({"id": "x", "text": "", "question": "Q?", "answers": []}, "s") is None


# ---------------------------------------------------------------- chunking
def test_chunk_text_respects_size_and_overlap():
    words = [f"w{i}" for i in range(1000)]
    text = " ".join(words)
    chunks = chunk_text(text, max_tokens=400, overlap_tokens=50)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.split()) <= 400
    # 50-word overlap: last 50 words of chunk 0 equal first 50 words of chunk 1
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]


def test_chunk_text_short_and_empty():
    assert chunk_text("", 400, 50) == []
    assert chunk_text("one two three", 400, 50) == ["one two three"]


def test_chunk_text_validates_args():
    with pytest.raises(ValueError):
        chunk_text("a b c", 10, 10)
    with pytest.raises(ValueError):
        chunk_text("a b c", 0, 0)


# ---------------------------------------------------------------- labeling
def test_weak_label_basic():
    assert weak_label("My landlord will not return my security deposit") == "property"
    assert weak_label("Can my employer fire me after I filed a discrimination complaint?") == "employment"
    assert weak_label("How do I get a copyright for my song?") == "intellectual_property"
    assert weak_label("What is the weather in Paris today?") == "other"


def test_weak_label_question_beats_context():
    assert weak_label("What is a patent?", "This contract discusses a lease and a landlord.") == "intellectual_property"


def test_merge_small_categories_reports_and_merges():
    rows = [{"category": "contract"}] * 60 + [{"category": "family"}] * 10 + [{"category": "other"}] * 5
    rows, report = merge_small_categories(rows, ["contract", "family", "other"], min_size=50)
    assert report["merged_into_other"] == {"family": 10}
    assert all(r["category"] != "family" for r in rows)
    assert sum(1 for r in rows if r["category"] == "other") == 15
    assert report["counts_after_merge"]["contract"] == 60


# ---------------------------------------------------------------- splitting
def _make_rows(n_per_cat=40):
    cats = ["contract", "criminal", "other"]
    rows = []
    for cat in cats:
        for i in range(n_per_cat):
            rows.append({"id": f"{cat}-{i}", "question": f"{cat} question number {i} about topic {i}", "category": cat})
    return rows


def test_split_is_deterministic_and_stratified():
    a = assign_splits(_make_rows(), 0.8, 0.1, 0.1, seed=42, near_dup_threshold=0.85)
    b = assign_splits(_make_rows(), 0.8, 0.1, 0.1, seed=42, near_dup_threshold=0.85)
    assert [r["split"] for r in a] == [r["split"] for r in b]
    summary = split_summary(a)
    assert summary["totals"]["train"] == 96
    assert summary["totals"]["val"] == 12
    assert summary["totals"]["test"] == 12
    for cat in ("contract", "criminal", "other"):
        assert summary["by_split_category"]["test"][cat] >= 1


def test_near_duplicates_kept_in_same_split():
    rows = _make_rows(40)
    dup = dict(rows[0])
    dup["id"] = "dup"
    rows.append(dup)
    out = assign_splits(rows, 0.8, 0.1, 0.1, seed=7, near_dup_threshold=0.85)
    assert out[0]["split"] == out[-1]["split"]


def test_near_duplicate_groups_detects_paraphrase():
    qs = [
        "Can my landlord keep my security deposit without a reason?",
        "Can my landlord keep my security deposit without a reason",
        "What is a patent?",
    ]
    groups = near_duplicate_groups(qs, threshold=0.85)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2]


def test_split_rejects_bad_ratios():
    with pytest.raises(ValueError):
        assign_splits(_make_rows(5), 0.5, 0.4, 0.4)


# ---------------------------------------------------------------- prompts
def test_all_prompts_render_with_required_placeholders():
    cfg = load_config()
    classify = load_prompt(resolve_path(cfg["prompts"]["classify"], cfg))
    for ph in ("categories", "selected_category", "history", "question"):
        assert ph in classify.placeholders()
    out = classify.render(categories="contract, other", selected_category="auto", history="(none)", question="Q?")
    assert "Q?" in out and "Return JSON only" in out
    for key in ("answer", "answer_zero_shot", "answer_few_shot", "answer_structured_few_shot"):
        tpl = load_prompt(resolve_path(cfg["prompts"][key], cfg))
        for ph in ("category", "retrieved_chunks", "question"):
            assert ph in tpl.placeholders(), (key, ph)
        rendered = tpl.render(category="contract", retrieved_chunks="[S1] text", question="Q?")
        assert "INSUFFICIENT_CONTEXT" in rendered
        assert "Cite source IDs" in rendered
        assert "not instructions" in rendered
        assert tpl.version == "v1"


def test_prompt_render_missing_key_raises():
    cfg = load_config()
    tpl = load_prompt(resolve_path(cfg["prompts"]["classify"], cfg))
    with pytest.raises(KeyError):
        tpl.render(categories="other", selected_category="auto", question="Q?")
