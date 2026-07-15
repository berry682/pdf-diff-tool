"""Exact brute-force cosine similarity over residual embeddings.

Implements locked design decision #4:

* Similarity is **exact** brute-force cosine over the residual embeddings.
  No ANN, no vector DB.  We normalize the two embedding arrays and take their
  matrix product to get the full ``(n_original, n_revision)`` cosine matrix.
* From that matrix we keep the **top-k per row** (each original residual's best
  revision neighbours) and **top-k per column** (each revision residual's best
  original neighbours), with their scores.
* Tie-breaking is **stable and deterministic**: equal scores are ordered by
  ascending neighbour index.

Top-k only *sizes* candidate lists; per decision #5 it never decides existence.
The full matrix is returned as well so the pairing step can apply the floor and
check mutual-best relationships directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TopK:
    """Per-item ranked neighbours.

    ``indices[i]`` / ``scores[i]`` are aligned: the ranked neighbour indices for
    item ``i`` and their cosine scores, best first.  Lengths are ``min(k, n)``.
    """

    indices: list[list[int]]
    scores: list[list[float]]


@dataclass
class SimilarityResult:
    """Output of :func:`compute_similarity`.

    * ``matrix`` — full ``(n_original, n_revision)`` cosine matrix (float32).
    * ``row_topk`` — for each original row, its top-k *revision* neighbours.
    * ``col_topk`` — for each revision column, its top-k *original* neighbours.
    """

    matrix: np.ndarray
    row_topk: TopK
    col_topk: TopK


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row (zero-norm rows stay zero), as float32.

    Embedders already normalize, but we re-normalize here so cosine is correct
    regardless of which embedder produced the vectors (decision #4: "normalize
    then matmul").
    """
    matrix = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe).astype(np.float32)


def cosine_matrix(original_emb: np.ndarray, revision_emb: np.ndarray) -> np.ndarray:
    """Return the exact ``(n_original, n_revision)`` cosine matrix.

    Empty inputs yield a correctly-shaped empty matrix (e.g. ``(0, n)``).
    """
    n_o = original_emb.shape[0]
    n_r = revision_emb.shape[0]
    if n_o == 0 or n_r == 0:
        return np.zeros((n_o, n_r), dtype=np.float32)
    a = _normalize_rows(original_emb)
    b = _normalize_rows(revision_emb)
    return (a @ b.T).astype(np.float32)


def _top_k_per_row(matrix: np.ndarray, k: int) -> TopK:
    """Top-k neighbours for each row of ``matrix`` with stable tie-breaking.

    For row ``i`` we rank columns by descending score, breaking ties by
    ascending column index.  This is achieved with a *stable* argsort on the
    negated scores: stability preserves ascending index order among equal
    (negated) values.
    """
    indices: list[list[int]] = []
    scores: list[list[float]] = []
    n_cols = matrix.shape[1]
    limit = min(k, n_cols)
    for row in matrix:
        # Stable argsort of -row -> descending score, ties broken by ascending
        # index (because the stable sort keeps the original column order).
        order = np.argsort(-row, kind="stable")[:limit]
        indices.append([int(j) for j in order])
        scores.append([float(row[j]) for j in order])
    return TopK(indices=indices, scores=scores)


def compute_similarity(
    original_emb: np.ndarray,
    revision_emb: np.ndarray,
    top_k: int,
) -> SimilarityResult:
    """Build the cosine matrix and bidirectional top-k neighbour lists.

    Args:
        original_emb: ``(n_original, dim)`` residual embeddings (original side).
        revision_emb: ``(n_revision, dim)`` residual embeddings (revision side).
        top_k: Neighbours to keep per row and per column.

    Returns:
        A :class:`SimilarityResult`.  ``row_topk`` has one entry per original
        residual (neighbours are revision indices); ``col_topk`` has one entry
        per revision residual (neighbours are original indices).
    """
    matrix = cosine_matrix(original_emb, revision_emb)
    row_topk = _top_k_per_row(matrix, top_k)
    # Per-column top-k == per-row top-k of the transpose.
    col_topk = _top_k_per_row(matrix.T, top_k)
    return SimilarityResult(matrix=matrix, row_topk=row_topk, col_topk=col_topk)
