from pathlib import Path

import cv2
import numpy as np

from step_match.evaluation import PredictionResult, evaluate_predictions
from step_match.dataset import GroundTruthEntry
from step_match.features import extract_features
from step_match.preprocess import process_image
from step_match.retrieval import ReferenceItem, retrieve
from step_match.visualization import build_inspection_records, select_records_for_visualization
from step_match.benchmark import run_true_step_view_benchmark, select_benchmark_subset
from step_match.view_mapping import evaluate_candidate_mappings


def _make_image(path: Path, kind: str) -> None:
    canvas = np.full((96, 96), 255, dtype=np.uint8)
    if kind == "rect":
        cv2.rectangle(canvas, (20, 20), (76, 70), 0, thickness=3)
    elif kind == "circle":
        cv2.circle(canvas, (48, 48), 22, 0, thickness=3)
    else:
        raise ValueError(kind)
    cv2.imwrite(str(path), canvas)


def _item(path: Path, step_file: str, view_name: str) -> ReferenceItem:
    processed = process_image(path)
    features = extract_features(processed)
    return ReferenceItem(path, step_file, view_name, processed, features)


def test_retrieval_prefers_matching_shape(tmp_path: Path) -> None:
    query_path = tmp_path / "query.png"
    rect_path = tmp_path / "rect.png"
    circle_path = tmp_path / "circle.png"
    _make_image(query_path, "rect")
    _make_image(rect_path, "rect")
    _make_image(circle_path, "circle")

    query = _item(query_path, "", "query")
    references = [
        _item(circle_path, "circle.step", "front"),
        _item(rect_path, "rect.step", "front"),
    ]
    ranked = retrieve(query, references, top_k=2)
    assert ranked[0].step_file == "rect.step"


def test_evaluation_tracks_top2_accuracy() -> None:
    predictions = [
        PredictionResult(
            png_filename="query.png",
            predicted_step="wrong.step",
            predicted_view="front",
            score=0.1,
            top_k=[
                type("Match", (), {"step_file": "wrong.step", "view_name": "front", "score": 0.1, "image_path": Path("a")})(),
                type("Match", (), {"step_file": "rect.step", "view_name": "top", "score": 0.09, "image_path": Path("b")})(),
            ],
        )
    ]
    ground_truth = {
        "query.png": GroundTruthEntry(
            png_filename="query.png",
            step_file="rect.step",
            view_name="top",
            scale=1.0,
            offset_x_frac=0.0,
            offset_y_frac=0.0,
            line_weight_mult=1.0,
            hidden_lines_included=False,
            dpi=100,
            background_color="white",
            line_color="#000000",
            canvas_size=256,
        )
    }
    metrics = evaluate_predictions(predictions, ground_truth)
    assert metrics["overall"]["top1_accuracy"] == 0.0
    assert metrics["overall"]["top2_accuracy"] == 1.0
    assert metrics["overall"]["mrr"] == 0.5
    assert metrics["by_view"]["top"]["top2_accuracy"] == 1.0


def test_visualization_record_selection_prefers_failures() -> None:
    details = {
        "a.png": {
            "predicted_step": "wrong.step",
            "predicted_view": "front",
            "score": 0.1,
            "top_contenders": [
                {"rank": 1, "step_file": "wrong.step", "view_name": "front", "score": 0.1, "image_path": "wrong.png"},
                {"rank": 2, "step_file": "right.step", "view_name": "top", "score": 0.05, "image_path": "right.png"},
            ],
        },
        "b.png": {
            "predicted_step": "right.step",
            "predicted_view": "top",
            "score": 0.2,
            "top_contenders": [
                {"rank": 1, "step_file": "right.step", "view_name": "top", "score": 0.2, "image_path": "right.png"},
            ],
        },
    }
    ground_truth = {
        "a.png": GroundTruthEntry(
            png_filename="a.png",
            step_file="right.step",
            view_name="top",
            scale=1.0,
            offset_x_frac=0.0,
            offset_y_frac=0.0,
            line_weight_mult=1.0,
            hidden_lines_included=False,
            dpi=100,
            background_color="white",
            line_color="#000000",
            canvas_size=256,
        ),
        "b.png": GroundTruthEntry(
            png_filename="b.png",
            step_file="right.step",
            view_name="top",
            scale=1.0,
            offset_x_frac=0.0,
            offset_y_frac=0.0,
            line_weight_mult=1.0,
            hidden_lines_included=False,
            dpi=100,
            background_color="white",
            line_color="#000000",
            canvas_size=256,
        ),
    }
    records = build_inspection_records(details, ground_truth)
    selected = select_records_for_visualization(records, limit=1)
    assert selected[0].png_filename == "a.png"


def test_benchmark_subset_is_stratified_by_view() -> None:
    ground_truth = {
        f"a{i}.png": GroundTruthEntry(
            png_filename=f"a{i}.png",
            step_file=f"s{i}.step",
            view_name="front",
            scale=1.0,
            offset_x_frac=0.0,
            offset_y_frac=0.0,
            line_weight_mult=1.0,
            hidden_lines_included=False,
            dpi=100,
            background_color="white",
            line_color="#000000",
            canvas_size=256,
        )
        for i in range(4)
    }
    ground_truth.update(
        {
            f"b{i}.png": GroundTruthEntry(
                png_filename=f"b{i}.png",
                step_file=f"t{i}.step",
                view_name="iso",
                scale=1.0,
                offset_x_frac=0.0,
                offset_y_frac=0.0,
                line_weight_mult=1.0,
                hidden_lines_included=False,
                dpi=100,
                background_color="white",
                line_color="#000000",
                canvas_size=256,
            )
            for i in range(4)
        }
    )
    selected = select_benchmark_subset(ground_truth, samples_per_view=2, seed=3)
    assert len(selected) == 4
    assert sum(entry.view_name == "front" for entry in selected) == 2
    assert sum(entry.view_name == "iso" for entry in selected) == 2


def test_true_step_view_benchmark_prefers_correct_view(tmp_path: Path) -> None:
    query_path = tmp_path / "query.png"
    top_path = tmp_path / "shape__top.png"
    front_path = tmp_path / "shape__front.png"
    _make_image(query_path, "rect")
    _make_image(top_path, "rect")
    _make_image(front_path, "circle")

    query = _item(query_path, "", "query")
    references = [
        _item(top_path, "shape.step", "top"),
        _item(front_path, "shape.step", "front"),
    ]
    ground_truth = [
        GroundTruthEntry(
            png_filename="query.png",
            step_file="shape.step",
            view_name="top",
            scale=1.0,
            offset_x_frac=0.0,
            offset_y_frac=0.0,
            line_weight_mult=1.0,
            hidden_lines_included=False,
            dpi=100,
            background_color="white",
            line_color="#000000",
            canvas_size=256,
        )
    ]
    run = run_true_step_view_benchmark(tmp_path, references, ground_truth)
    assert run.metrics["true_step_view_top1"] == 1.0
    assert run.rows[0]["predicted_view"] == "top"


def test_view_mapping_analysis_can_recover_simple_swap() -> None:
    rows = [
        {
            "png_filename": "a.png",
            "truth_step": "shape.step",
            "truth_view": "front",
            "predicted_view": "right",
            "truth_view_rank": 2,
            "view_scores": [
                {"view_name": "right", "score": 0.8},
                {"view_name": "front", "score": 0.6},
            ],
        },
        {
            "png_filename": "b.png",
            "truth_step": "shape.step",
            "truth_view": "right",
            "predicted_view": "front",
            "truth_view_rank": 2,
            "view_scores": [
                {"view_name": "front", "score": 0.7},
                {"view_name": "right", "score": 0.5},
            ],
        },
    ]
    results = evaluate_candidate_mappings(rows)
    assert results[0].top1_accuracy == 1.0
