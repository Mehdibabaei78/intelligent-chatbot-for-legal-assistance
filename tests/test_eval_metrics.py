"""Offline tests for evaluation metric helpers."""
from __future__ import annotations

import pytest

from eval.metrics import bleu_score, latency_percentiles, recall_at_k, rouge_l_f1, share_good_ratings


def test_rouge_l_identical_and_disjoint():
    assert rouge_l_f1("the cat sat on the mat", ["the cat sat on the mat"]) == pytest.approx(1.0)
    assert rouge_l_f1("completely different words", ["zzz qqq"]) == pytest.approx(0.0)
    partial = rouge_l_f1("the cat sat on the mat", ["the cat sat"])
    assert 0.6 < partial < 1.0


def test_bleu_scores_range_and_refusals_included():
    refs = ["A lease is a contract.", "An employer can fire an at-will employee."]
    good = bleu_score(refs, refs)
    assert good == pytest.approx(100.0, abs=1.0)
    bad = bleu_score(["I cannot answer this from the sources.", "I cannot answer this from the sources."], refs)
    assert 0.0 <= bad < 30.0


def test_recall_at_k():
    hits = [{"record_ids": ["r1", "r2"]}, {"record_ids": ["x"]}]
    assert recall_at_k([["r1"], ["r1"]], hits, k=5) == pytest.approx(0.5)
    assert recall_at_k([["r1"]], [{"record_ids": []}], k=5) == pytest.approx(0.0)


def test_latency_percentiles_and_relevance():
    p = latency_percentiles([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert p["p50"] == pytest.approx(0.55, abs=0.1)
    assert p["p95"] <= 1.0
    assert share_good_ratings([5, 4, 3, 2, 5, 1, 4, 4, 5, 2]) == pytest.approx(0.6)
    assert share_good_ratings([]) is None
