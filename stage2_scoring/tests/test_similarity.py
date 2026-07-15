"""Tests for stage2_scoring.similarity — exact cosine + deterministic bidirectional top-k.

Vectors are hand-built 2-D unit-ish vectors so the cosines are known by hand:

    original:  o0 = [1, 0]   o1 = [0, 1]
    revision:  r0 = [1, 0]   r1 = [1, 1]   r2 = [0, 1]   r3 = [1, 0]

Cosines (after normalization):

           r0     r1      r2     r3
    o0     1.0    0.707   0.0    1.0
    o1     0.0    0.707   1.0    0.0

r0 and r3 are identical, giving o0 a tie (both 1.0); o0/o1 tie for r1 (both
0.707).  These ties exercise the "ascending index wins" rule.
"""

from __future__ import annotations

import math

import numpy as np

from stage2_scoring.similarity import compute_similarity, cosine_matrix


SQRT_HALF = 1.0 / math.sqrt(2.0)  # 0.70710678...


def _orig() -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


def _rev() -> np.ndarray:
    return np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)


# ---------------------------------------------------------------------------
# Cosine matrix
# ---------------------------------------------------------------------------

class TestCosineMatrix:
    def test_shape(self) -> None:
        assert cosine_matrix(_orig(), _rev()).shape == (2, 4)

    def test_known_values(self) -> None:
        m = cosine_matrix(_orig(), _rev())
        expected = np.array(
            [[1.0, SQRT_HALF, 0.0, 1.0],
             [0.0, SQRT_HALF, 1.0, 0.0]],
            dtype=np.float32,
        )
        assert np.allclose(m, expected, atol=1e-6)

    def test_empty_original(self) -> None:
        assert cosine_matrix(np.zeros((0, 2), np.float32), _rev()).shape == (0, 4)

    def test_empty_revision(self) -> None:
        assert cosine_matrix(_orig(), np.zeros((0, 2), np.float32)).shape == (2, 0)

    def test_unnormalized_input_is_normalized(self) -> None:
        # Scaling a vector must not change its cosines.
        scaled_orig = _orig() * 7.0
        m = cosine_matrix(scaled_orig, _rev())
        assert np.allclose(m[0], [1.0, SQRT_HALF, 0.0, 1.0], atol=1e-6)


# ---------------------------------------------------------------------------
# Row direction: original -> revision neighbours
# ---------------------------------------------------------------------------

class TestRowTopK:
    def test_o0_topk_content_and_order_with_tie(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=3)
        # o0 scores: r0=1, r3=1 (tie -> lower index first), r1=0.707, r2=0
        assert res.row_topk.indices[0] == [0, 3, 1]
        assert np.allclose(res.row_topk.scores[0], [1.0, 1.0, SQRT_HALF], atol=1e-6)

    def test_o1_topk_content_and_order(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=3)
        # o1 scores: r2=1, r1=0.707, then r0=0 / r3=0 (tie -> r0 first)
        assert res.row_topk.indices[1] == [2, 1, 0]
        assert np.allclose(res.row_topk.scores[1], [1.0, SQRT_HALF, 0.0], atol=1e-6)

    def test_k_limits_length(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=2)
        assert all(len(r) == 2 for r in res.row_topk.indices)


# ---------------------------------------------------------------------------
# Column direction: revision -> original neighbours
# ---------------------------------------------------------------------------

class TestColTopK:
    def test_col_count(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=2)
        assert len(res.col_topk.indices) == 4  # one per revision residual

    def test_r1_tie_breaks_to_lower_original_index(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=2)
        # r1 = [1,1]: cos with o0 and o1 both 0.707 -> o0 first (lower index)
        assert res.col_topk.indices[1] == [0, 1]
        assert np.allclose(res.col_topk.scores[1], [SQRT_HALF, SQRT_HALF], atol=1e-6)

    def test_r2_orders_by_score(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=2)
        # r2 = [0,1]: o1=1, o0=0
        assert res.col_topk.indices[2] == [1, 0]
        assert np.allclose(res.col_topk.scores[2], [1.0, 0.0], atol=1e-6)

    def test_r0_only_original_neighbours(self) -> None:
        res = compute_similarity(_orig(), _rev(), top_k=2)
        # r0 = [1,0]: o0=1, o1=0
        assert res.col_topk.indices[0] == [0, 1]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_repeated_runs_identical() -> None:
    a = compute_similarity(_orig(), _rev(), top_k=4)
    b = compute_similarity(_orig(), _rev(), top_k=4)
    assert a.row_topk.indices == b.row_topk.indices
    assert a.col_topk.indices == b.col_topk.indices
    assert np.array_equal(a.matrix, b.matrix)
