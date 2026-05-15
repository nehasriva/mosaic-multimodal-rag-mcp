"""Tests for query deduplication logic — no API calls required."""

from mosaic.models import QueryResult
from mosaic.pipeline.query import _deduplicate


def _result(content: str, similarity: float = 0.8) -> QueryResult:
    return QueryResult(
        content=content,
        similarity=similarity,
        source="/fake/file.txt",
        media_type="text",
        chunk_index=0,
        total_chunks=1,
    )


def test_unique_results_all_kept():
    results = [
        _result("The cat sat on the mat."),
        _result("Distributed systems require consensus algorithms."),
        _result("Python supports type hints via the typing module."),
    ]
    out = _deduplicate(results, threshold=0.85)
    assert len(out) == 3


def test_near_duplicate_removed():
    base = "The quick brown fox jumps over the lazy dog near the river."
    near_dupe = "The quick brown fox jumps over the lazy dog near the riverbank."
    results = [_result(base, 0.9), _result(near_dupe, 0.7)]
    out = _deduplicate(results, threshold=0.85)
    assert len(out) == 1
    # Higher-similarity result is kept (it comes first)
    assert out[0].similarity == 0.9


def test_exact_duplicate_removed():
    text = "Exact same content repeated twice in results."
    results = [_result(text, 0.9), _result(text, 0.8)]
    out = _deduplicate(results, threshold=0.85)
    assert len(out) == 1


def test_empty_input():
    assert _deduplicate([], threshold=0.85) == []


def test_single_result_unchanged():
    r = _result("Only one result here.")
    assert _deduplicate([r], threshold=0.85) == [r]


def test_threshold_zero_keeps_all_but_exact():
    # At threshold=0.0 even slightly different content should pass
    results = [
        _result("alpha beta gamma"),
        _result("delta epsilon zeta"),
    ]
    out = _deduplicate(results, threshold=0.0)
    assert len(out) == 2


def test_order_preserved():
    results = [
        _result("first result", 0.9),
        _result("second unique result about databases", 0.7),
        _result("third unique result about networking", 0.6),
    ]
    out = _deduplicate(results, threshold=0.85)
    assert [r.similarity for r in out] == [0.9, 0.7, 0.6]
