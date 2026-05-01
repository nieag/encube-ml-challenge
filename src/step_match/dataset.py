from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


CANONICAL_VIEWS = ("front", "back", "top", "bottom", "left", "right", "iso", "section_aa")


@dataclass(frozen=True)
class GroundTruthEntry:
    png_filename: str
    step_file: str
    view_name: str
    scale: float
    offset_x_frac: float
    offset_y_frac: float
    line_weight_mult: float
    hidden_lines_included: bool
    dpi: int
    background_color: str
    line_color: str
    canvas_size: int


def load_ground_truth(path: Path) -> List[GroundTruthEntry]:
    raw = json.loads(path.read_text())
    return [GroundTruthEntry(**item) for item in raw]


def ground_truth_by_png(path: Path) -> Dict[str, GroundTruthEntry]:
    return {entry.png_filename: entry for entry in load_ground_truth(path)}


def step_files(step_dir: Path) -> List[Path]:
    return sorted(step_dir.glob("*.step"))


def png_files(png_dir: Path) -> List[Path]:
    return sorted(path for path in png_dir.glob("*.png") if path.is_file())


def iter_reference_images(reference_dir: Path) -> Iterable[Path]:
    return sorted(reference_dir.glob("*.png"))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def maybe_ground_truth(path: Optional[Path]) -> Optional[Dict[str, GroundTruthEntry]]:
    if path is None or not path.exists():
        return None
    return ground_truth_by_png(path)
