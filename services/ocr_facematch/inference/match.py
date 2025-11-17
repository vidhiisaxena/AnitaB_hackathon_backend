"""
Face embedding matching helpers.
"""

from __future__ import annotations

import numpy as np

from services.ocr_facematch.utils.common import LOGGER


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    """
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


class FaceMatcher:
    """
    Compare embeddings and produce similarity score with boolean threshold.
    """

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def compare(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> dict:
        similarity = cosine_similarity(embedding_a, embedding_b)
        is_match = similarity >= self.threshold
        LOGGER.info("Face match similarity=%.3f threshold=%.2f", similarity, self.threshold)
        return {"similarity": similarity, "is_match": is_match}

