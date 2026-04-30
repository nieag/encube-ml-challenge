from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np

from step_match.preprocess import ProcessedImage


@dataclass(frozen=True)
class ImageFeatures:
    vector: np.ndarray
    metadata: Dict[str, float]


def _projection_histograms(binary: np.ndarray, bins: int = 32) -> np.ndarray:
    row_sum = binary.sum(axis=1).astype(np.float32)
    col_sum = binary.sum(axis=0).astype(np.float32)
    row_hist = cv2.resize(row_sum[:, None], (1, bins), interpolation=cv2.INTER_AREA).ravel()
    col_hist = cv2.resize(col_sum[:, None], (1, bins), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([row_hist, col_hist])


def _contour_descriptor(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(8, dtype=np.float32)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    x, y, w, h = cv2.boundingRect(contour)
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    rect_area = float(max(w * h, 1))
    return np.array(
        [
            area,
            perimeter,
            w,
            h,
            area / rect_area,
            hull_area / rect_area if rect_area else 0.0,
            area / hull_area if hull_area else 0.0,
            perimeter / max(np.sqrt(area), 1.0),
        ],
        dtype=np.float32,
    )


def extract_features(image: ProcessedImage) -> ImageFeatures:
    binary = image.binary
    edge = image.edge
    occupancy = float((binary > 0).mean())
    edge_density = float((edge > 0).mean())
    moments = cv2.HuMoments(cv2.moments(binary)).flatten().astype(np.float32)
    signed_hu = np.sign(moments) * np.log1p(np.abs(moments))
    hist = _projection_histograms(binary)
    contour = _contour_descriptor(binary)
    vector = np.concatenate(
        [
            np.array([occupancy, edge_density], dtype=np.float32),
            signed_hu,
            hist.astype(np.float32),
            contour,
        ]
    )
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return ImageFeatures(
        vector=vector.astype(np.float32),
        metadata={"occupancy": occupancy, "edge_density": edge_density},
    )

