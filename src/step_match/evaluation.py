from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

from step_match.dataset import GroundTruthEntry
from step_match.reference import parse_reference_name
from step_match.retrieval import RankedMatch


@dataclass(frozen=True)
class PredictionResult:
    png_filename: str
    predicted_step: str
    predicted_view: str
    score: float
    top_k: List[RankedMatch]


def _empty_metrics() -> Dict[str, float]:
    return {
        "count": 0.0,
        "top1_accuracy": 0.0,
        "top2_accuracy": 0.0,
        "top5_accuracy": 0.0,
        "view_accuracy": 0.0,
        "mrr": 0.0,
    }


def _rank_of_truth(prediction: PredictionResult, truth_step: str) -> int | None:
    for idx, item in enumerate(prediction.top_k, start=1):
        if item.step_file == truth_step:
            return idx
    return None


def _base_view_name(view_name: str) -> str:
    pseudo_path = Path(f"shape__{view_name}.png")
    _, _, base_view = parse_reference_name(pseudo_path)
    return base_view


def compute_basic_metrics(
    predictions: Iterable[PredictionResult],
    ground_truth: Mapping[str, GroundTruthEntry],
) -> Dict[str, float]:
    total = 0
    top1 = 0
    top2 = 0
    top5 = 0
    view = 0
    reciprocal_rank = 0.0
    for prediction in predictions:
        truth = ground_truth.get(prediction.png_filename)
        if truth is None:
            continue
        total += 1
        if prediction.predicted_step == truth.step_file:
            top1 += 1
        rank = _rank_of_truth(prediction, truth.step_file)
        if rank is not None and rank <= 2:
            top2 += 1
        if rank is not None and rank <= 5:
            top5 += 1
            reciprocal_rank += 1.0 / rank
        if _base_view_name(prediction.predicted_view) == truth.view_name:
            view += 1
    if total == 0:
        return _empty_metrics()
    return {
        "count": float(total),
        "top1_accuracy": top1 / total,
        "top2_accuracy": top2 / total,
        "top5_accuracy": top5 / total,
        "view_accuracy": view / total,
        "mrr": reciprocal_rank / total,
    }


def evaluate_predictions(
    predictions: Iterable[PredictionResult],
    ground_truth: Dict[str, GroundTruthEntry],
) -> Dict[str, object]:
    prediction_list = list(predictions)
    overall = compute_basic_metrics(prediction_list, ground_truth)

    by_view_predictions: Dict[str, List[PredictionResult]] = defaultdict(list)
    by_hidden_predictions: Dict[str, List[PredictionResult]] = defaultdict(list)
    section_predictions: List[PredictionResult] = []
    non_section_predictions: List[PredictionResult] = []

    for prediction in prediction_list:
        truth = ground_truth.get(prediction.png_filename)
        if truth is None:
            continue
        by_view_predictions[truth.view_name].append(prediction)
        hidden_key = "hidden_on" if truth.hidden_lines_included else "hidden_off"
        by_hidden_predictions[hidden_key].append(prediction)
        if truth.view_name == "section_aa":
            section_predictions.append(prediction)
        else:
            non_section_predictions.append(prediction)

    by_view = {
        view_name: compute_basic_metrics(items, ground_truth)
        for view_name, items in sorted(by_view_predictions.items())
    }
    by_hidden = {
        key: compute_basic_metrics(items, ground_truth)
        for key, items in sorted(by_hidden_predictions.items())
    }
    slices = {
        "section_aa": compute_basic_metrics(section_predictions, ground_truth),
        "non_section": compute_basic_metrics(non_section_predictions, ground_truth),
    }
    return {
        "overall": overall,
        "by_view": by_view,
        "by_hidden_lines": by_hidden,
        "slices": slices,
    }
