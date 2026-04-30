from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import cv2
import numpy as np

from step_match.features import ImageFeatures
from step_match.preprocess import ProcessedImage


@dataclass(frozen=True)
class ReferenceItem:
    image_path: Path
    step_file: str
    view_name: str
    processed: ProcessedImage
    features: ImageFeatures


@dataclass(frozen=True)
class RankedMatch:
    step_file: str
    view_name: str
    score: float
    image_path: Path


@dataclass(frozen=True)
class ScoreBreakdown:
    feature_score: float
    chamfer_distance: float
    total_score: float


def chamfer_distance(query_edge: np.ndarray, ref_edge: np.ndarray) -> float:
    if query_edge.shape != ref_edge.shape:
        raise ValueError("Edge images must have the same shape")
    inv_ref = (ref_edge == 0).astype(np.uint8)
    dist = cv2.distanceTransform(inv_ref, cv2.DIST_L2, 3)
    q_mask = query_edge > 0
    if not np.any(q_mask):
        return float(dist.mean())
    return float(dist[q_mask].mean())


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def score_breakdown(query: ReferenceItem, reference: ReferenceItem) -> ScoreBreakdown:
    feature_score = _cosine_similarity(query.features.vector, reference.features.vector)
    chamfer = chamfer_distance(query.processed.edge, reference.processed.edge)
    total_score = feature_score - 0.05 * chamfer
    return ScoreBreakdown(
        feature_score=feature_score,
        chamfer_distance=chamfer,
        total_score=total_score,
    )


def score_match(query: ReferenceItem, reference: ReferenceItem) -> float:
    return score_breakdown(query, reference).total_score


def retrieve(query: ReferenceItem, references: Sequence[ReferenceItem], top_k: int = 5) -> List[RankedMatch]:
    ranked = [
        RankedMatch(
            step_file=reference.step_file,
            view_name=reference.view_name,
            score=score_match(query, reference),
            image_path=reference.image_path,
        )
        for reference in references
    ]
    ranked.sort(key=lambda item: item.score, reverse=True)
    return ranked[:top_k]


def collapse_by_step(matches: Iterable[RankedMatch]) -> List[RankedMatch]:
    best_by_step: Dict[str, RankedMatch] = {}
    for match in matches:
        current = best_by_step.get(match.step_file)
        if current is None or match.score > current.score:
            best_by_step[match.step_file] = match
    collapsed = list(best_by_step.values())
    collapsed.sort(key=lambda item: item.score, reverse=True)
    return collapsed
