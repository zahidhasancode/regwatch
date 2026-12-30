"""Reciprocal rank fusion: combining two rankings without trusting their scores.

A BM25 score of 12.3 and a cosine similarity of 0.41 are on unrelated scales, so
they cannot be added or averaged without a normalisation that is itself a guess.
RRF ignores the scores and uses only each item's rank in each list:

    score(item) = sum over lists of 1 / (k + rank of item in that list)

k = 60 is the value from the paper that introduced it (Cormack, Clarke and
Büttcher, SIGIR 2009) and the usual default. It damps the advantage of the very
top ranks, so one confident list cannot drown out the other.

Written here rather than taken from LlamaIndex's `QueryFusionRetriever` so it
works without the retrieval extra installed, and so the BM25 fallback never
depends on a package it is meant to survive the absence of.
"""

from __future__ import annotations

from collections.abc import Sequence

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked lists of ids into one, best first, as (id, score) pairs.

    An id repeated within one list counts once, at its best rank. Ties are
    broken by the best rank the id reached in any list, then by which list
    ranked it first, so the output is deterministic.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    scores: dict[str, float] = {}
    best: dict[str, tuple[int, int]] = {}
    for list_index, ranking in enumerate(rankings):
        seen: set[str] = set()
        for rank, key in enumerate(ranking, start=1):
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in best or (rank, list_index) < best[key]:
                best[key] = (rank, list_index)

    return sorted(scores.items(), key=lambda kv: (-kv[1], *best[kv[0]]))
