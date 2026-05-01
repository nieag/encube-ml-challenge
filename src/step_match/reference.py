from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import signal
from typing import Callable, Iterable, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from step_match.dataset import CANONICAL_VIEWS, ensure_dir, iter_reference_images, png_files, step_files
from step_match.features import extract_features
from step_match.preprocess import process_image
from step_match.rendering import CadQueryRenderer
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


def _rotate_image(image: np.ndarray, angle_deg: int) -> np.ndarray:
    if angle_deg % 360 == 0:
        return image
    if angle_deg % 360 == 90:
        return np.rot90(image, k=3).copy()
    if angle_deg % 360 == 180:
        return np.rot90(image, k=2).copy()
    if angle_deg % 360 == 270:
        return np.rot90(image, k=1).copy()
    raise ValueError(f"Unsupported in-plane rotation: {angle_deg}")


def _clean_binary_variant(image: np.ndarray) -> np.ndarray:
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((2, 2), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = np.where(binary > 0, 0, 255).astype(np.uint8)
    return cleaned


def _view_variant_specs(rotation_jitter_deg: float) -> list[tuple[str, tuple[float, float, float]]]:
    specs = [("canonical", (0.0, 0.0, 0.0))]
    if rotation_jitter_deg > 0:
        specs.extend(
            [
                (f"pitch_p{int(rotation_jitter_deg)}", (rotation_jitter_deg, 0.0, 0.0)),
                (f"pitch_m{int(rotation_jitter_deg)}", (-rotation_jitter_deg, 0.0, 0.0)),
                (f"yaw_p{int(rotation_jitter_deg)}", (0.0, rotation_jitter_deg, 0.0)),
                (f"yaw_m{int(rotation_jitter_deg)}", (0.0, -rotation_jitter_deg, 0.0)),
            ]
        )
    return specs


def _image_variant_names(include_clean_binary_variant: bool) -> list[str]:
    names = ["base"]
    if include_clean_binary_variant:
        names.append("clean")
    return names


def _mode_suffix(render_mode: str) -> str | None:
    if render_mode == "wireframe":
        return None
    if render_mode == "svg_visible":
        return "visible"
    if render_mode == "svg_hidden":
        return "hidden"
    return render_mode


class _RenderTimeout(Exception):
    pass


def _timeout_handler(signum: int, frame: object) -> None:
    raise _RenderTimeout()


def _call_with_timeout(
    fn: Callable[[str, tuple[float, float, float]], np.ndarray],
    view_name: str,
    extra_rotation: tuple[float, float, float],
    timeout_sec: float,
) -> np.ndarray | None:
    if timeout_sec <= 0:
        return fn(view_name, extra_rotation)

    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    try:
        return fn(view_name, extra_rotation)
    except _RenderTimeout:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _render_step_records(
    step_path: Path,
    output_dir: Path,
    renderers: Sequence[Renderer],
    views: Sequence[str],
    view_variant_specs: Sequence[tuple[str, tuple[float, float, float]]],
    image_variant_names: Sequence[str],
    inplane_rotations: Sequence[int],
    per_render_timeout_sec: float = 0.0,
) -> list[ReferenceRecord]:
    records: list[ReferenceRecord] = []
    wireframe_renderer = next(
        (
            item
            for item in renderers
            if isinstance(item, CadQueryRenderer) and item.render_mode == "wireframe"
        ),
        None,
    )
    for renderer in renderers:
        if isinstance(renderer, CadQueryRenderer):
            compound = renderer._load_compound(step_path)
            if compound is None:
                continue
            render_fn = lambda view_name, extra_rotation, _renderer=renderer, _compound=compound: _renderer.render_compound(
                _compound, view_name, extra_rotation=extra_rotation
            )
            render_mode = renderer.render_mode
            fallback_compound = compound
        else:
            render_fn = lambda view_name, extra_rotation, _renderer=renderer: _renderer.render(
                step_path, view_name, extra_rotation=extra_rotation
            )
            render_mode = "unknown"
            fallback_compound = None

        for view_name in views:
            for view_variant_name, extra_rotation in view_variant_specs:
                rendered = _call_with_timeout(render_fn, view_name, extra_rotation, per_render_timeout_sec)
                effective_render_mode = render_mode
                if (
                    rendered is None
                    and isinstance(renderer, CadQueryRenderer)
                    and render_mode != "wireframe"
                    and wireframe_renderer is not None
                    and fallback_compound is not None
                ):
                    rendered = wireframe_renderer.render_compound(
                        fallback_compound,
                        view_name,
                        extra_rotation=extra_rotation,
                    )
                    effective_render_mode = "wireframe_fallback"
                if rendered is None:
                    continue
                for image_variant_name in image_variant_names:
                    variant_image = rendered if image_variant_name == "base" else _clean_binary_variant(rendered)
                    for angle_deg in inplane_rotations:
                        rotated = _rotate_image(variant_image, angle_deg)
                        suffix_parts = [view_name]
                        mode_suffix = _mode_suffix(effective_render_mode)
                        if mode_suffix is not None:
                            suffix_parts.append(mode_suffix)
                        if view_variant_name != "canonical":
                            suffix_parts.append(view_variant_name)
                        if image_variant_name != "base":
                            suffix_parts.append(image_variant_name)
                        if angle_deg % 360 != 0:
                            suffix_parts.append(f"rot{angle_deg % 360}")
                        filename = f"{step_path.stem}__{'__'.join(suffix_parts)}.png"
                        output_path = output_dir / filename
                        Image.fromarray(rotated).save(output_path)
                        full_view_name = "__".join(suffix_parts)
                        records.append(
                            ReferenceRecord(
                                image_path=str(output_path),
                                step_file=step_path.name,
                                view_name=full_view_name,
                            )
                        )
    return records


def _render_step_records_worker(
    step_path_str: str,
    output_dir_str: str,
    renderer_configs: Sequence[dict[str, object]],
    views: Sequence[str],
    rotation_jitter_deg: float,
    inplane_rotations: Sequence[int],
    include_clean_binary_variant: bool,
    per_render_timeout_sec: float,
) -> list[dict[str, str]]:
    step_path = Path(step_path_str)
    output_dir = Path(output_dir_str)
    renderers = [CadQueryRenderer(**config) for config in renderer_configs]
    records = _render_step_records(
        step_path=step_path,
        output_dir=output_dir,
        renderers=renderers,
        views=views,
        view_variant_specs=_view_variant_specs(rotation_jitter_deg),
        image_variant_names=_image_variant_names(include_clean_binary_variant),
        inplane_rotations=inplane_rotations,
        per_render_timeout_sec=per_render_timeout_sec,
    )
    return [asdict(record) for record in records]


def prepare_reference_renders(
    step_dir: Path,
    output_dir: Path,
    renderer: Renderer | None = None,
    renderers: Sequence[Renderer] | None = None,
    views: Sequence[str] = CANONICAL_VIEWS,
    step_paths: Sequence[Path] | None = None,
    progress: Optional[Callable[[Path, str, Path], None]] = None,
    rotation_jitter_deg: float = 0.0,
    inplane_rotations: Sequence[int] = (0,),
    include_clean_binary_variant: bool = False,
    jobs: int = 1,
    per_render_timeout_sec: float = 0.0,
) -> List[ReferenceRecord]:
    ensure_dir(output_dir)
    records: List[ReferenceRecord] = []
    steps = list(step_paths) if step_paths is not None else step_files(step_dir)
    view_variant_specs = _view_variant_specs(rotation_jitter_deg)
    image_variant_names = _image_variant_names(include_clean_binary_variant)
    active_renderers = list(renderers) if renderers is not None else ([renderer] if renderer is not None else [])
    if not active_renderers:
        raise ValueError("At least one renderer must be provided")
    if jobs > 1 and all(isinstance(item, CadQueryRenderer) for item in active_renderers):
        renderer_configs = [item.get_config() for item in active_renderers if isinstance(item, CadQueryRenderer)]
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            futures = [
                executor.submit(
                    _render_step_records_worker,
                    str(step_path),
                    str(output_dir),
                    renderer_configs,
                    tuple(views),
                    rotation_jitter_deg,
                    tuple(inplane_rotations),
                    include_clean_binary_variant,
                    per_render_timeout_sec,
                )
                for step_path in steps
            ]
            for step_path, future in zip(steps, futures):
                step_records = [ReferenceRecord(**payload) for payload in future.result()]
                records.extend(step_records)
                if progress is not None:
                    for record in step_records:
                        _, _, base_view = parse_reference_name(Path(record.image_path))
                        progress(step_path, base_view, Path(record.image_path))
    else:
        for step_path in steps:
            step_records = _render_step_records(
                step_path=step_path,
                output_dir=output_dir,
                renderers=active_renderers,
                views=views,
                view_variant_specs=view_variant_specs,
                image_variant_names=image_variant_names,
                inplane_rotations=inplane_rotations,
                per_render_timeout_sec=per_render_timeout_sec,
            )
            records.extend(step_records)
            if progress is not None:
                for record in step_records:
                    _, _, base_view = parse_reference_name(Path(record.image_path))
                    progress(step_path, base_view, Path(record.image_path))
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps([asdict(record) for record in records], indent=2))
    return records
