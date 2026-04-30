from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

from PIL import Image, ImageDraw, ImageOps

from step_match.dataset import GroundTruthEntry
from step_match.preprocess import process_image


@dataclass(frozen=True)
class InspectionRecord:
    png_filename: str
    predicted_step: str
    predicted_view: str
    truth_step: str | None
    truth_view: str | None
    correct: bool | None
    top_contenders: List[Dict[str, object]]


def build_inspection_records(
    details: Mapping[str, Dict[str, object]],
    ground_truth: Mapping[str, GroundTruthEntry] | None = None,
) -> List[InspectionRecord]:
    records: List[InspectionRecord] = []
    for png_filename, payload in sorted(details.items()):
        truth = ground_truth.get(png_filename) if ground_truth is not None else None
        predicted_step = str(payload["predicted_step"])
        predicted_view = str(payload["predicted_view"])
        records.append(
            InspectionRecord(
                png_filename=png_filename,
                predicted_step=predicted_step,
                predicted_view=predicted_view,
                truth_step=truth.step_file if truth is not None else None,
                truth_view=truth.view_name if truth is not None else None,
                correct=(predicted_step == truth.step_file) if truth is not None else None,
                top_contenders=list(payload.get("top_contenders", [])),
            )
        )
    return records


def select_records_for_visualization(
    records: Sequence[InspectionRecord],
    limit: int = 24,
) -> List[InspectionRecord]:
    wrong = [record for record in records if record.correct is False]
    right = [record for record in records if record.correct is True]
    unknown = [record for record in records if record.correct is None]
    selected = wrong[:limit]
    if len(selected) < limit:
        selected.extend(right[: max(0, limit - len(selected))])
    if len(selected) < limit:
        selected.extend(unknown[: max(0, limit - len(selected))])
    return selected


def _thumb(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def write_inspection_contact_sheet(
    records: Sequence[InspectionRecord],
    query_dir: Path,
    output_path: Path,
    tile_size: tuple[int, int] = (220, 220),
) -> None:
    if not records:
        raise ValueError("No records available for visualization")

    padding = 18
    title_height = 64
    text_gap = 68
    cols = 2
    rows = len(records)
    width = cols * tile_size[0] + (cols + 1) * padding
    height = rows * (tile_size[1] + title_height + text_gap) + padding
    canvas = Image.new("RGB", (width, height), "#f4f4f1")
    draw = ImageDraw.Draw(canvas)

    for row, record in enumerate(records):
        y_top = padding + row * (tile_size[1] + title_height + text_gap)

        query_path = query_dir / record.png_filename
        query_image = _thumb(query_path, tile_size)
        canvas.paste(query_image, (padding, y_top + title_height))
        query_border = "#2f7d32" if record.correct else "#a33a3a" if record.correct is False else "#666666"
        draw.rectangle(
            [padding, y_top + title_height, padding + tile_size[0], y_top + title_height + tile_size[1]],
            outline=query_border,
            width=4,
        )
        draw.text((padding, y_top), f"Query: {record.png_filename}", fill="black")
        if record.truth_step is not None:
            draw.text((padding, y_top + 20), f"Truth: {record.truth_step} [{record.truth_view}]", fill="#444444")
        draw.text((padding, y_top + 40), f"Pred:  {record.predicted_step} [{record.predicted_view}]", fill=query_border)

        if record.top_contenders:
            best = record.top_contenders[0]
            ref_path = Path(str(best["image_path"]))
            ref_image = _thumb(ref_path, tile_size)
            x_ref = 2 * padding + tile_size[0]
            canvas.paste(ref_image, (x_ref, y_top + title_height))
            draw.rectangle(
                [x_ref, y_top + title_height, x_ref + tile_size[0], y_top + title_height + tile_size[1]],
                outline="#1f4f99",
                width=4,
            )
            draw.text((x_ref, y_top), f"Top1: {best['step_file']} [{best['view_name']}]", fill="black")
            score = float(best["score"])
            draw.text((x_ref, y_top + 20), f"Score: {score:.4f}", fill="#444444")
            if len(record.top_contenders) > 1:
                second = record.top_contenders[1]
                draw.text(
                    (x_ref, y_top + 40),
                    f"Top2: {second['step_file']} [{second['view_name']}] {float(second['score']):.4f}",
                    fill="#444444",
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def _normalized_thumb(path: Path, size: tuple[int, int]) -> Image.Image | None:
    if not path.exists():
        return None
    processed = process_image(path, out_size=size[0])
    image = Image.fromarray(255 - processed.binary).convert("RGB")
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def write_normalized_debug_sheet(
    records: Sequence[InspectionRecord],
    query_dir: Path,
    reference_dir: Path,
    output_path: Path,
    tile_size: tuple[int, int] = (180, 180),
) -> None:
    if not records:
        raise ValueError("No records available for visualization")

    padding = 16
    title_height = 72
    cols = 4
    rows = len(records)
    width = cols * tile_size[0] + (cols + 1) * padding
    height = rows * (tile_size[1] + title_height + 24) + padding
    canvas = Image.new("RGB", (width, height), "#f8f8f6")
    draw = ImageDraw.Draw(canvas)
    labels = ["Raw Query", "Norm Query", "Norm Top1", "Norm Truth"]

    for row, record in enumerate(records):
        y_top = padding + row * (tile_size[1] + title_height + 24)
        header = f"{record.png_filename} | pred={record.predicted_step}[{record.predicted_view}]"
        if record.truth_step is not None:
            header += f" | truth={record.truth_step}[{record.truth_view}]"
        draw.text((padding, y_top), header, fill="black")

        query_path = query_dir / record.png_filename
        raw_query = _thumb(query_path, tile_size)
        norm_query = _normalized_thumb(query_path, tile_size)

        top1_path = None
        if record.top_contenders:
            top1_path = Path(str(record.top_contenders[0]["image_path"]))
        norm_top1 = _normalized_thumb(top1_path, tile_size) if top1_path is not None else None

        truth_path = None
        if record.truth_step is not None and record.truth_view is not None:
            truth_path = reference_dir / f"{Path(record.truth_step).stem}__{record.truth_view}.png"
        norm_truth = _normalized_thumb(truth_path, tile_size) if truth_path is not None else None

        images = [raw_query, norm_query, norm_top1, norm_truth]
        query_border = "#2f7d32" if record.correct else "#a33a3a" if record.correct is False else "#666666"

        for col, (label, image) in enumerate(zip(labels, images)):
            x = padding + col * (tile_size[0] + padding)
            draw.text((x, y_top + 22), label, fill="#444444")
            y_img = y_top + title_height
            if image is None:
                image = Image.new("RGB", tile_size, "white")
                ImageDraw.Draw(image).text((10, tile_size[1] // 2 - 8), "missing", fill="#888888")
            canvas.paste(image, (x, y_img))
            outline = query_border if col == 0 else "#1f4f99"
            draw.rectangle([x, y_img, x + tile_size[0], y_img + tile_size[1]], outline=outline, width=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_true_step_view_sheet(
    rows: Sequence[Dict[str, object]],
    query_dir: Path,
    output_path: Path,
    tile_size: tuple[int, int] = (150, 150),
) -> None:
    if not rows:
        raise ValueError("No rows available for visualization")

    padding = 14
    title_height = 70
    cols = 8
    rows_count = len(rows)
    width = cols * tile_size[0] + (cols + 1) * padding
    height = rows_count * (tile_size[1] + title_height + 22) + padding
    canvas = Image.new("RGB", (width, height), "#f8f8f6")
    draw = ImageDraw.Draw(canvas)

    for row_idx, row in enumerate(rows):
        y_top = padding + row_idx * (tile_size[1] + title_height + 22)
        header = (
            f"{row['png_filename']} | truth={row['truth_step']}[{row['truth_view']}] "
            f"| best={row['predicted_view']} | truth_rank={row['truth_view_rank']}"
        )
        draw.text((padding, y_top), header, fill="black")

        query_path = query_dir / str(row["png_filename"])
        query_image = _thumb(query_path, tile_size)
        x = padding
        y_img = y_top + title_height
        canvas.paste(query_image, (x, y_img))
        draw.text((x, y_top + 24), "Query", fill="#444444")
        draw.rectangle([x, y_img, x + tile_size[0], y_img + tile_size[1]], outline="#666666", width=3)

        for col_idx, candidate in enumerate(row["view_scores"], start=1):
            x = padding + col_idx * (tile_size[0] + padding)
            image_path = Path(str(candidate["image_path"]))
            image = _thumb(image_path, tile_size) if image_path.exists() else Image.new("RGB", tile_size, "white")
            canvas.paste(image, (x, y_img))
            is_truth = bool(candidate["is_truth_view"])
            is_best = int(candidate.get("base_rank", candidate["rank"])) == 1
            outline = "#2f7d32" if is_truth else "#1f4f99" if is_best else "#888888"
            draw.rectangle([x, y_img, x + tile_size[0], y_img + tile_size[1]], outline=outline, width=3)
            draw.text(
                (x, y_top + 24),
                f"{candidate.get('base_view', candidate['view_name'])} r{candidate.get('base_rank', candidate['rank'])}",
                fill="black",
            )
            draw.text(
                (x, y_top + 42),
                f"{float(candidate['score']):.4f}",
                fill="#444444",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_case_pack_sheet(
    case: Mapping[str, object],
    query_dir: Path,
    output_path: Path,
    tile_size: tuple[int, int] = (150, 150),
) -> None:
    padding = 14
    title_height = 72
    cols = 8
    row_count = 4
    width = cols * tile_size[0] + (cols + 1) * padding
    height = row_count * (tile_size[1] + 54) + title_height + 2 * padding
    canvas = Image.new("RGB", (width, height), "#f8f8f6")
    draw = ImageDraw.Draw(canvas)

    header = (
        f"{case['png_filename']} | truth={case['truth_step']}[{case['truth_view']}] "
        f"| classical={case['classical_pred_step']}[{case['classical_pred_view']}] "
        f"| dino={case['dino_pred_step']}[{case['dino_pred_view']}]"
    )
    draw.text((padding, padding), header, fill="black")

    query_path = query_dir / str(case["png_filename"])
    y_img = padding + title_height
    x = padding
    query_image = _thumb(query_path, tile_size)
    canvas.paste(query_image, (x, y_img))
    draw.text((x, padding + 24), "Query", fill="#444444")
    draw.rectangle([x, y_img, x + tile_size[0], y_img + tile_size[1]], outline="#666666", width=3)

    def draw_bank(
        row_idx: int,
        title: str,
        candidates: Sequence[Mapping[str, object]],
        color: str,
        subtitle: str | None = None,
    ) -> None:
        y_text = padding + title_height + row_idx * (tile_size[1] + 54) - 28
        y_row = padding + title_height + row_idx * (tile_size[1] + 54)
        draw.text((padding, y_text), title, fill="black")
        if subtitle:
            draw.text((padding + 180, y_text), subtitle, fill="#444444")
        for idx, candidate in enumerate(candidates):
            x = padding + idx * (tile_size[0] + padding)
            image_path = Path(str(candidate["image_path"]))
            image = _thumb(image_path, tile_size) if image_path.exists() else Image.new("RGB", tile_size, "white")
            canvas.paste(image, (x, y_row))
            is_truth = bool(candidate.get("is_truth_view"))
            outline = "#2f7d32" if is_truth else color
            draw.rectangle([x, y_row, x + tile_size[0], y_row + tile_size[1]], outline=outline, width=3)
            draw.text((x, y_row + tile_size[1] + 6), str(candidate["view_name"]), fill="#444444")

    draw_bank(
        1,
        "True STEP Bank",
        case["true_step_candidates"],
        "#888888",
        f"{case['truth_step']} [{case['truth_view']}]",
    )
    draw_bank(
        2,
        "Classical Pred STEP Bank",
        case["classical_step_candidates"],
        "#1f4f99",
        f"{case['classical_pred_step']} [{case['classical_pred_view']}]",
    )
    draw_bank(
        3,
        "DINO Pred STEP Bank",
        case["dino_step_candidates"],
        "#a55d00",
        f"{case['dino_pred_step']} [{case['dino_pred_view']}]",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_true_pair_sheet(
    rows: Sequence[Dict[str, object]],
    query_dir: Path,
    output_path: Path,
    tile_size: tuple[int, int] = (220, 220),
) -> None:
    if not rows:
        raise ValueError("No rows available for visualization")

    padding = 18
    title_height = 64
    cols = 2
    rows_count = len(rows)
    width = cols * tile_size[0] + (cols + 1) * padding
    height = rows_count * (tile_size[1] + title_height + 24) + padding
    canvas = Image.new("RGB", (width, height), "#f8f8f6")
    draw = ImageDraw.Draw(canvas)

    for row_idx, row in enumerate(rows):
        y_top = padding + row_idx * (tile_size[1] + title_height + 24)
        header = (
            f"{row['png_filename']} | truth={row['truth_step']}[{row['truth_view']}] "
            f"| predicted={row['predicted_view']} | truth_rank={row['truth_view_rank']}"
        )
        draw.text((padding, y_top), header, fill="black")

        query_path = query_dir / str(row["png_filename"])
        query_image = _thumb(query_path, tile_size)

        truth_candidate = None
        for candidate in row["view_scores"]:
            if bool(candidate["is_truth_view"]):
                truth_candidate = candidate
                break

        truth_image = None
        truth_label = "Truth Render"
        if truth_candidate is not None:
            truth_path = Path(str(truth_candidate["image_path"]))
            if truth_path.exists():
                truth_image = _thumb(truth_path, tile_size)
                truth_label = (
                    f"Truth Render [{truth_candidate.get('base_view', truth_candidate['view_name'])}] "
                    f"{float(truth_candidate['score']):.4f}"
                )

        items = [("Query", query_image, "#666666"), (truth_label, truth_image, "#2f7d32")]
        for col_idx, (label, image, outline) in enumerate(items):
            x = padding + col_idx * (tile_size[0] + padding)
            draw.text((x, y_top + 24), label, fill="#444444")
            y_img = y_top + title_height
            if image is None:
                image = Image.new("RGB", tile_size, "white")
                ImageDraw.Draw(image).text((10, tile_size[1] // 2 - 8), "missing", fill="#888888")
            canvas.paste(image, (x, y_img))
            draw.rectangle([x, y_img, x + tile_size[0], y_img + tile_size[1]], outline=outline, width=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_sample_debug_sheet(
    rows: Sequence[Dict[str, object]],
    query_dir: Path,
    output_path: Path,
    tile_size: tuple[int, int] = (200, 200),
) -> None:
    if not rows:
        raise ValueError("No rows available for visualization")

    padding = 18
    title_height = 82
    cols = 3
    rows_count = len(rows)
    width = cols * tile_size[0] + (cols + 1) * padding
    height = rows_count * (tile_size[1] + title_height + 24) + padding
    canvas = Image.new("RGB", (width, height), "#f8f8f6")
    draw = ImageDraw.Draw(canvas)

    for row_idx, row in enumerate(rows):
        y_top = padding + row_idx * (tile_size[1] + title_height + 24)
        header = (
            f"{row['png_filename']} | truth={row['truth_step']}[{row['truth_view']}] "
            f"| pred={row['predicted_view']} | truth_rank={row['truth_view_rank']}"
        )
        draw.text((padding, y_top), header, fill="black")

        query_path = query_dir / str(row["png_filename"])
        query_image = _thumb(query_path, tile_size)

        truth_candidate = None
        for candidate in row["view_scores"]:
            if bool(candidate["is_truth_view"]):
                truth_candidate = candidate
                break

        best_candidate = None
        if row.get("base_view_scores"):
            best_candidate = row["base_view_scores"][0]
        elif row.get("view_scores"):
            best_candidate = row["view_scores"][0]

        items = [
            ("Query", query_image, "#666666"),
            ("Truth Render", _thumb(Path(str(truth_candidate["image_path"])), tile_size) if truth_candidate else None, "#2f7d32"),
            ("Top Pred", _thumb(Path(str(best_candidate["image_path"])), tile_size) if best_candidate else None, "#1f4f99"),
        ]

        sublabels = [
            "",
            f"{truth_candidate.get('base_view', truth_candidate.get('view_name'))} {float(truth_candidate['score']):.4f}" if truth_candidate else "missing",
            f"{best_candidate.get('base_view', best_candidate.get('view_name'))} {float(best_candidate['score']):.4f}" if best_candidate else "missing",
        ]

        for col_idx, ((label, image, outline), sublabel) in enumerate(zip(items, sublabels)):
            x = padding + col_idx * (tile_size[0] + padding)
            draw.text((x, y_top + 24), label, fill="#444444")
            if sublabel:
                draw.text((x, y_top + 44), sublabel, fill="#666666")
            y_img = y_top + title_height
            if image is None:
                image = Image.new("RGB", tile_size, "white")
                ImageDraw.Draw(image).text((10, tile_size[1] // 2 - 8), "missing", fill="#888888")
            canvas.paste(image, (x, y_img))
            draw.rectangle([x, y_img, x + tile_size[0], y_img + tile_size[1]], outline=outline, width=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
