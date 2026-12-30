import pytest

from regwatch.retrieval.fusion import RRF_K, reciprocal_rank_fusion


def test_an_item_both_lists_rank_beats_one_only_one_list_ranks_first():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
    order = [key for key, _ in fused]
    # b: 1/62 + 1/61; a: 1/61 + 1/63 — b edges it; d and c trail.
    assert order[:2] == ["b", "a"]
    assert set(order) == {"a", "b", "c", "d"}


def test_scores_are_the_textbook_formula():
    fused = dict(reciprocal_rank_fusion([["x"], ["y", "x"]]))
    assert fused["x"] == pytest.approx(1 / (RRF_K + 1) + 1 / (RRF_K + 2))
    assert fused["y"] == pytest.approx(1 / (RRF_K + 1))


def test_ties_are_broken_deterministically_by_first_list():
    # Each is first in exactly one list: equal scores.
    fused = reciprocal_rank_fusion([["lexical-top"], ["vector-top"]])
    assert [k for k, _ in fused] == ["lexical-top", "vector-top"]


def test_a_repeat_within_one_list_counts_once_at_its_best_rank():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert fused["a"] == pytest.approx(1 / (RRF_K + 1))
    assert fused["b"] == pytest.approx(1 / (RRF_K + 3))


def test_empty_inputs_fuse_to_nothing():
    assert reciprocal_rank_fusion([[], []]) == []
    assert reciprocal_rank_fusion([]) == []


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)
