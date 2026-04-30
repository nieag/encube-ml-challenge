from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

from step_match.dataset import GroundTruthEntry
from step_match.evaluation import PredictionResult, evaluate_predictions
from step_match.reference import build_query_item, parse_reference_name
from step_match.retrieval import ReferenceItem, collapse_by_step, retrieve, score_breakdown
from step_match.visualization import (
    build_inspection_records,
    write_case_pack_sheet,
    select_records_for_visualization,
    write_inspection_contact_sheet,
    write_normalized_debug_sheet,
    write_sample_debug_sheet,
    write_true_pair_sheet,
    write_true_step_view_sheet,
)


@dataclass(frozen=True)
class BenchmarkRun:
    predictions: List[PredictionResult]
    details: Dict[str, Dict[str, object]]
    selected_pngs: List[str]
    metrics: Dict[str, object]


@dataclass(frozen=True)
class ViewBenchmarkRun:
    rows: List[Dict[str, object]]
    metrics: Dict[str, object]


def select_benchmark_subset(
    ground_truth: Mapping[str, GroundTruthEntry],
    samples_per_view: int,
    seed: int,
) -> List[GroundTruthEntry]:
    rng = random.Random(seed)
    by_view: Dict[str, List[GroundTruthEntry]] = {}
    for entry in ground_truth.values():
        by_view.setdefault(entry.view_name, []).append(entry)
    selected: List[GroundTruthEntry] = []
    for view_name in sorted(by_view):
        items = list(by_view[view_name])
        rng.shuffle(items)
        selected.extend(items[:samples_per_view])
    selected.sort(key=lambda entry: (entry.view_name, entry.png_filename))
    return selected


def run_benchmark_subset(
    png_dir: Path,
    references: Sequence[ReferenceItem],
    benchmark_entries: Sequence[GroundTruthEntry],
    top_k: int,
    inspect_top_n: int,
) -> BenchmarkRun:
    predictions: List[PredictionResult] = []
    details: Dict[str, Dict[str, object]] = {}
    for entry in benchmark_entries:
        png_path = png_dir / entry.png_filename
        query = build_query_item(png_path)
        ranked = collapse_by_step(retrieve(query, references, top_k=top_k * 4))
        top_matches = ranked[:top_k]
        best = top_matches[0]
        predictions.append(
            PredictionResult(
                png_filename=entry.png_filename,
                predicted_step=best.step_file,
                predicted_view=best.view_name,
                score=best.score,
                top_k=top_matches,
            )
        )
        truth_rank = None
        for idx, item in enumerate(top_matches, start=1):
            if item.step_file == entry.step_file:
                truth_rank = idx
                break
        details[entry.png_filename] = {
            "predicted_step": best.step_file,
            "predicted_view": best.view_name,
            "score": best.score,
            "truth_step": entry.step_file,
            "truth_view": entry.view_name,
            "truth_rank_top_k": truth_rank,
            "top_contenders": [
                {
                    "rank": idx + 1,
                    "step_file": item.step_file,
                    "view_name": item.view_name,
                    "score": item.score,
                    "image_path": str(item.image_path),
                }
                for idx, item in enumerate(top_matches[: max(2, inspect_top_n)])
            ],
        }
    gt_map = {entry.png_filename: entry for entry in benchmark_entries}
    metrics = evaluate_predictions(predictions, gt_map)
    return BenchmarkRun(
        predictions=predictions,
        details=details,
        selected_pngs=[entry.png_filename for entry in benchmark_entries],
        metrics=metrics,
    )


def write_benchmark_visuals(
    details: Mapping[str, Dict[str, object]],
    ground_truth: Mapping[str, GroundTruthEntry],
    png_dir: Path,
    reference_dir: Path,
    output_path: Path,
    debug_output_path: Path,
    limit: int,
) -> None:
    records = build_inspection_records(details, ground_truth)
    selected = select_records_for_visualization(records, limit=limit)
    write_inspection_contact_sheet(selected, query_dir=png_dir, output_path=output_path)
    write_normalized_debug_sheet(
        selected,
        query_dir=png_dir,
        reference_dir=reference_dir,
        output_path=debug_output_path,
    )


def run_true_step_view_benchmark(
    png_dir: Path,
    references: Sequence[ReferenceItem],
    benchmark_entries: Sequence[GroundTruthEntry],
) -> ViewBenchmarkRun:
    refs_by_step: Dict[str, List[ReferenceItem]] = defaultdict(list)
    for item in references:
        refs_by_step[item.step_file].append(item)

    rows: List[Dict[str, object]] = []
    top1 = 0
    top2 = 0
    reciprocal_rank = 0.0
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for entry in benchmark_entries:
        query = build_query_item(png_dir / entry.png_filename)
        step_refs = refs_by_step.get(entry.step_file, [])
        if not step_refs:
            continue

        scored = []
        for ref in step_refs:
            breakdown = score_breakdown(query, ref)
            _, _, base_view = parse_reference_name(ref.image_path)
            scored.append(
                {
                    "view_name": ref.view_name,
                    "base_view": base_view,
                    "image_path": str(ref.image_path),
                    "score": breakdown.total_score,
                    "feature_score": breakdown.feature_score,
                    "chamfer_distance": breakdown.chamfer_distance,
                }
            )
        scored.sort(key=lambda item: float(item["score"]), reverse=True)
        truth_rank = None
        best_per_base: Dict[str, Dict[str, object]] = {}
        for item in scored:
            base_view = str(item["base_view"])
            current = best_per_base.get(base_view)
            if current is None or float(item["score"]) > float(current["score"]):
                best_per_base[base_view] = item
        base_ranked = sorted(best_per_base.values(), key=lambda item: float(item["score"]), reverse=True)
        for idx, item in enumerate(base_ranked, start=1):
            item["base_rank"] = idx
            if item["base_view"] == entry.view_name:
                truth_rank = idx
        for idx, item in enumerate(scored, start=1):
            item["rank"] = idx
            item["is_truth_view"] = item["base_view"] == entry.view_name
        best_view = str(base_ranked[0]["base_view"])
        if truth_rank == 1:
            top1 += 1
        if truth_rank is not None and truth_rank <= 2:
            top2 += 1
        if truth_rank is not None:
            reciprocal_rank += 1.0 / truth_rank
        confusion[entry.view_name][best_view] += 1
        rows.append(
            {
                "png_filename": entry.png_filename,
                "truth_step": entry.step_file,
                "truth_view": entry.view_name,
                "predicted_view": best_view,
                "truth_view_rank": truth_rank,
                "view_scores": scored,
                "base_view_scores": base_ranked,
            }
        )

    total = max(len(rows), 1)
    metrics = {
        "count": len(rows),
        "true_step_view_top1": top1 / total,
        "true_step_view_top2": top2 / total,
        "true_step_view_mrr": reciprocal_rank / total,
        "confusion": {k: dict(v) for k, v in sorted(confusion.items())},
    }
    return ViewBenchmarkRun(rows=rows, metrics=metrics)


def write_view_benchmark_visuals(
    rows: Sequence[Dict[str, object]],
    png_dir: Path,
    output_path: Path,
    true_pair_output_path: Path,
    limit: int,
) -> None:
    selected = sorted(rows, key=lambda row: (row["truth_view_rank"] or 999, str(row["png_filename"])), reverse=True)[:limit]
    write_true_step_view_sheet(selected, query_dir=png_dir, output_path=output_path)
    best_first = sorted(rows, key=lambda row: ((row["truth_view_rank"] or 999), str(row["png_filename"])))
    write_true_pair_sheet(best_first[:limit], query_dir=png_dir, output_path=true_pair_output_path)


def select_sample_debug_rows(
    rows: Sequence[Dict[str, object]],
    limit: int,
    mode: str,
) -> List[Dict[str, object]]:
    non_section = [row for row in rows if row["truth_view"] != "section_aa"]
    if mode == "best":
        ordered = sorted(non_section, key=lambda row: ((row["truth_view_rank"] or 999), str(row["png_filename"])))
    elif mode == "worst":
        ordered = sorted(non_section, key=lambda row: (row["truth_view_rank"] or 999, str(row["png_filename"])), reverse=True)
    else:
        best = sorted(non_section, key=lambda row: ((row["truth_view_rank"] or 999), str(row["png_filename"])))[: max(1, limit // 2)]
        worst = sorted(non_section, key=lambda row: (row["truth_view_rank"] or 999, str(row["png_filename"])), reverse=True)[: max(1, limit - len(best))]
        seen = set()
        ordered = []
        for row in best + worst:
            name = str(row["png_filename"])
            if name in seen:
                continue
            seen.add(name)
            ordered.append(row)
    return ordered[:limit]


def build_sample_debug_manifest(
    rows: Sequence[Dict[str, object]],
    ground_truth: Mapping[str, GroundTruthEntry],
    step_dir: Path,
) -> List[Dict[str, object]]:
    manifest: List[Dict[str, object]] = []
    for row in rows:
        truth = ground_truth[str(row["png_filename"])]
        truth_candidate = next((candidate for candidate in row["view_scores"] if bool(candidate["is_truth_view"])), None)
        best_candidate = row["base_view_scores"][0] if row.get("base_view_scores") else None
        manifest.append(
            {
                "png_filename": row["png_filename"],
                "truth_step": truth.step_file,
                "truth_step_path": str((step_dir / truth.step_file).resolve()),
                "truth_view": truth.view_name,
                "truth_view_rank": row["truth_view_rank"],
                "predicted_view": row["predicted_view"],
                "hidden_lines_included": truth.hidden_lines_included,
                "scale": truth.scale,
                "offset_x_frac": truth.offset_x_frac,
                "offset_y_frac": truth.offset_y_frac,
                "line_weight_mult": truth.line_weight_mult,
                "dpi": truth.dpi,
                "canvas_size": truth.canvas_size,
                "truth_render_path": str(truth_candidate["image_path"]) if truth_candidate else None,
                "top_pred_render_path": str(best_candidate["image_path"]) if best_candidate else None,
            }
        )
    return manifest


def build_case_pack_manifest(
    png_filenames: Sequence[str],
    ground_truth: Mapping[str, GroundTruthEntry],
    classical_details: Mapping[str, Dict[str, object]],
    dino_details: Mapping[str, Dict[str, object]],
    reference_dir: Path,
    step_dir: Path,
) -> List[Dict[str, object]]:
    def build_step_candidates(step_file: str, truth_view: str | None = None) -> List[Dict[str, object]]:
        candidates = []
        for view_name in ("front", "back", "top", "bottom", "left", "right", "iso"):
            image_path = reference_dir / f"{Path(step_file).stem}__{view_name}.png"
            candidates.append(
                {
                    "view_name": view_name,
                    "image_path": str(image_path),
                    "exists": image_path.exists(),
                    "is_truth_view": truth_view == view_name,
                }
            )
        return candidates

    manifest: List[Dict[str, object]] = []
    for png_filename in png_filenames:
        truth = ground_truth[png_filename]
        classical = classical_details[png_filename]
        dino = dino_details[png_filename]

        manifest.append(
            {
                "png_filename": png_filename,
                "truth_step": truth.step_file,
                "truth_step_path": str(step_dir / truth.step_file),
                "truth_view": truth.view_name,
                "true_step_candidates": build_step_candidates(truth.step_file, truth.view_name),
                "classical_pred_step": str(classical["predicted_step"]),
                "classical_pred_view": str(classical["predicted_view"]),
                "classical_pred_image_path": str(classical["top_contenders"][0]["image_path"]),
                "classical_step_candidates": build_step_candidates(str(classical["predicted_step"])),
                "dino_pred_step": str(dino["predicted_step"]),
                "dino_pred_view": str(dino["predicted_view"]),
                "dino_pred_image_path": str(dino["top_contenders"][0]["image_path"]),
                "dino_step_candidates": build_step_candidates(str(dino["predicted_step"])),
            }
        )
    return manifest


def write_case_pack_artifacts(
    manifest: Sequence[Dict[str, object]],
    query_dir: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for case in manifest:
        sheet_path = output_dir / f"{Path(str(case['png_filename'])).stem}_case_pack.png"
        write_case_pack_sheet(case, query_dir=query_dir, output_path=sheet_path)
