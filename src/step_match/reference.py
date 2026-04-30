from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

from PIL import Image

from step_match.dataset import CANONICAL_VIEWS, ensure_dir, iter_reference_images, png_files, step_files
from step_match.features import extract_features
from step_match.preprocess import process_image
from step_match.rendering.base import Renderer
from step_match.retrieval import ReferenceItem


@dataclass(frozen=True)
class ReferenceRecord:
    image_path: str
    step_file: str
    view_name: str


def parse_reference_name(path: Path) -> tuple[str, str, str]:
    stem = path.stem
    parts = stem.split("__")
    if len(parts) < 2:
        raise ValueError(f"Unexpected reference image name: {path.name}")
    step_file = f"{parts[0]}.step"
    base_view = parts[1]
    full_view_name = "__".join(parts[1:])
    return step_file, full_view_name, base_view


def build_reference_items(reference_dir: Path) -> List[ReferenceItem]:
    items: List[ReferenceItem] = []
    for image_path in iter_reference_images(reference_dir):
        step_file, view_name, _ = parse_reference_name(image_path)
        processed = process_image(image_path)
        features = extract_features(processed)
        items.append(
            ReferenceItem(
                image_path=image_path,
                step_file=step_file,
                view_name=view_name,
                processed=processed,
                features=features,
            )
        )
    return items


def build_query_item(image_path: Path) -> ReferenceItem:
    processed = process_image(image_path)
    features = extract_features(processed)
    return ReferenceItem(
        image_path=image_path,
        step_file="",
        view_name="query",
        processed=processed,
        features=features,
    )


def prepare_reference_renders(
    step_dir: Path,
    output_dir: Path,
    renderer: Renderer,
    views: Sequence[str] = CANONICAL_VIEWS,
    progress: Optional[Callable[[Path, str, Path], None]] = None,
    rotation_jitter_deg: float = 0.0,
) -> List[ReferenceRecord]:
    ensure_dir(output_dir)
    records: List[ReferenceRecord] = []
    variant_specs = [("canonical", (0.0, 0.0, 0.0))]
    if rotation_jitter_deg > 0:
        variant_specs.extend(
            [
                (f"pitch_p{int(rotation_jitter_deg)}", (rotation_jitter_deg, 0.0, 0.0)),
                (f"pitch_m{int(rotation_jitter_deg)}", (-rotation_jitter_deg, 0.0, 0.0)),
                (f"yaw_p{int(rotation_jitter_deg)}", (0.0, rotation_jitter_deg, 0.0)),
                (f"yaw_m{int(rotation_jitter_deg)}", (0.0, -rotation_jitter_deg, 0.0)),
            ]
        )
    for step_path in step_files(step_dir):
        for view_name in views:
            for variant_name, extra_rotation in variant_specs:
                image = renderer.render(step_path, view_name, extra_rotation=extra_rotation)
                filename = f"{step_path.stem}__{view_name}.png"
                if variant_name != "canonical":
                    filename = f"{step_path.stem}__{view_name}__{variant_name}.png"
                output_path = output_dir / filename
                Image.fromarray(image).save(output_path)
                if progress is not None:
                    progress(step_path, view_name, output_path)
                records.append(
                    ReferenceRecord(
                        image_path=str(output_path),
                        step_file=step_path.name,
                        view_name=view_name if variant_name == "canonical" else f"{view_name}__{variant_name}",
                    )
                )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps([asdict(record) for record in records], indent=2))
    return records
