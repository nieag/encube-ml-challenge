from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ProcessedImage:
    grayscale: np.ndarray
    binary: np.ndarray
    edge: np.ndarray
    bbox: Tuple[int, int, int, int]


def load_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L")
    return np.array(image)


def threshold_foreground(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    return binary


def foreground_bbox(binary: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(binary > 0)
    if len(xs) == 0 or len(ys) == 0:
        return 0, 0, binary.shape[1], binary.shape[0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return x0, y0, x1, y1


def crop_and_center(binary: np.ndarray, out_size: int = 256, margin: float = 0.08) -> np.ndarray:
    x0, y0, x1, y1 = foreground_bbox(binary)
    crop = binary[y0:y1, x0:x1]
    if crop.size == 0:
        crop = np.zeros((out_size, out_size), dtype=np.uint8)
        return crop

    h, w = crop.shape
    side = max(h, w)
    pad = max(4, int(side * margin))
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.uint8)
    y_off = (canvas.shape[0] - h) // 2
    x_off = (canvas.shape[1] - w) // 2
    canvas[y_off : y_off + h, x_off : x_off + w] = crop
    resized = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return resized


def process_image(path: Path, out_size: int = 256) -> ProcessedImage:
    gray = load_image(path)
    binary = threshold_foreground(gray)
    bbox = foreground_bbox(binary)
    normalized = crop_and_center(binary, out_size=out_size)
    edge = cv2.Canny(normalized, 50, 150)
    return ProcessedImage(grayscale=gray, binary=normalized, edge=edge, bbox=bbox)

