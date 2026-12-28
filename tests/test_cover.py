"""Tests for per-query cover retrieval."""

import numpy as np
import pytest

import mir_eval


@pytest.mark.parametrize(
    "refs, ranking, options, expected",
    [
        ([7, 105, 31], [99, 105, 22, 7], {}, (0.5, 2 / 3, 1 / 3, 0.5)),
        ([1, 1, 2], [1, 1, 2], {}, (2 / 3, 1, 5 / 6, 1)),
        ([1, 2, 3], [1, 2, 3], {"k": 2}, (1, 2 / 3, 1, 1)),
        ([1, 2], [1], {"k": 4}, (0.25, 0.5, 0.5, 1)),
        ([1], [2, 1], {"k": 1}, (0, 0, 0, 0)),
        ([0, 1], [0, 0, 1], {"query_id": 0, "k": np.int64(1)}, (1, 1, 1, 1)),
        ([0], [0], {"query_id": 0}, (0, 0, 0, 0)),
        ([], [], {}, (0, 0, 0, 0)),
        ([1], [], {}, (0, 0, 0, 0)),
        ([], [1], {}, (0, 0, 0, 0)),
        ([1], [1], {"k": 0}, (0, 0, 0, 0)),
        ([("a", 2)], ["x", ("a", 2)], {}, (0.5, 1, 0.5, 0.5)),
    ],
)
def test_evaluate(refs, ranking, options, expected):
    scores = mir_eval.cover.evaluate(iter(refs), iter(ranking), **options)
    assert scores == pytest.approx(
        dict(zip(["Precision", "Recall", "Average Precision", "Reciprocal Rank"], expected, strict=True))
    )


@pytest.mark.parametrize("k", [-1, False, np.bool_(True), 1.5, "1"])
def test_invalid_cutoff(k):
    with pytest.raises(ValueError, match="k"):
        mir_eval.cover.evaluate([], [], k=k)


def test_cutoff_consumes_only_required_items():
    ranking = iter(["query", "a", "b"])
    mir_eval.cover.evaluate(["a"], ranking, k=1, query_id="query")
    assert next(ranking) == "b"


def test_inputs_unchanged():
    refs = {"a", "b"}
    ranking = np.array(["a", "b"])
    mir_eval.cover.evaluate(refs, ranking, query_id="a")
    assert refs == {"a", "b"}
    np.testing.assert_array_equal(ranking, ["a", "b"])
