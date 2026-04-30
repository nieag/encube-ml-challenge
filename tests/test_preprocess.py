from pathlib import Path

import cv2
import numpy as np

from step_match.features import extract_features
from step_match.preprocess import crop_and_center, process_image


def test_crop_and_center_preserves_foreground(tmp_path: Path) -> None:
    image = np.full((64, 64), 0, dtype=np.uint8)
    image[20:40, 10:30] = 255
    centered = crop_and_center(image, out_size=64)
    assert centered.shape == (64, 64)
    assert centered.sum() > 0


def test_process_image_extracts_nonzero_features(tmp_path: Path) -> None:
    image = np.full((80, 80), 255, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (60, 50), 0, thickness=3)
    path = tmp_path / "sample.png"
    cv2.imwrite(str(path), image)
    processed = process_image(path)
    features = extract_features(processed)
    assert processed.binary.shape == (256, 256)
    assert features.vector.shape[0] > 10
    assert np.linalg.norm(features.vector) > 0

