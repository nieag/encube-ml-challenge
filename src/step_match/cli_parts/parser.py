from __future__ import annotations

import argparse
from pathlib import Path

from step_match.cli_parts import handlers
from step_match.dataset import CANONICAL_VIEWS


def _add_prepare_reference(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    prepare = subparsers.add_parser("prepare-reference", help="Render STEP files into canonical view images")
    prepare.add_argument("--step-dir", type=Path, default=Path("step_files"))
    prepare.add_argument("--step-files", nargs="*", default=None)
    prepare.add_argument("--output-dir", type=Path, default=Path("artifacts/reference_renders"))
    prepare.add_argument("--image-size", type=int, default=768)
    prepare.add_argument("--views", nargs="+", default=list(CANONICAL_VIEWS))
    prepare.add_argument("--view-preset", type=str, default="aligned_v1")
    prepare.add_argument("--render-modes", nargs="+", default=["wireframe"], choices=["wireframe", "svg_visible", "svg_hidden"])
    prepare.add_argument("--line-thickness", type=int, default=2)
    prepare.add_argument("--rotation-jitter-deg", type=float, default=0.0)
    prepare.add_argument("--inplane-rotations", nargs="+", type=int, default=[0])
    prepare.add_argument("--include-clean-binary-variant", action="store_true")
    prepare.add_argument("--jobs", type=int, default=1)
    prepare.add_argument("--per-render-timeout-sec", type=float, default=0.0)
    prepare.set_defaults(func=handlers.prepare_reference)

    section = subparsers.add_parser("prepare-section-aa", help="Render only the section_aa view for STEP files")
    section.add_argument("--step-dir", type=Path, default=Path("step_files"))
    section.add_argument("--step-files", nargs="*", default=None)
    section.add_argument("--output-dir", type=Path, default=Path("artifacts/reference_renders_section_aa"))
    section.add_argument("--image-size", type=int, default=768)
    section.add_argument("--view-preset", type=str, default="aligned_v1")
    section.add_argument("--render-modes", nargs="+", default=["wireframe"], choices=["wireframe", "svg_visible", "svg_hidden"])
    section.add_argument("--line-thickness", type=int, default=2)
    section.add_argument("--rotation-jitter-deg", type=float, default=0.0)
    section.add_argument("--inplane-rotations", nargs="+", type=int, default=[0])
    section.add_argument("--include-clean-binary-variant", action="store_true")
    section.add_argument("--jobs", type=int, default=1)
    section.add_argument("--per-render-timeout-sec", type=float, default=0.0)
    section.set_defaults(func=handlers.prepare_section_aa)


def _add_baseline_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    baseline = subparsers.add_parser("evaluate-baseline", help="Run deterministic retrieval over rendered references")
    baseline.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders"))
    baseline.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    baseline.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    baseline.add_argument("--output", type=Path, default=Path("artifacts/predictions/baseline_solution.json"))
    baseline.add_argument("--bonus-output", type=Path, default=Path("artifacts/predictions/baseline_bonus_projection.json"))
    baseline.add_argument("--top-k", type=int, default=5)
    baseline.add_argument("--details-output", type=Path, default=Path("artifacts/predictions/baseline_details.json"))
    baseline.add_argument("--metrics-output", type=Path, default=Path("artifacts/predictions/baseline_metrics.json"))
    baseline.add_argument("--inspect-top-n", type=int, default=2)
    baseline.set_defaults(func=handlers.evaluate_baseline)

    inspect = subparsers.add_parser("inspect-predictions", help="Create a visual contact sheet of query images and top matches")
    inspect.add_argument("--details-input", type=Path, required=True)
    inspect.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    inspect.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    inspect.add_argument("--output", type=Path, default=Path("artifacts/reports/inspection_sheet.png"))
    inspect.add_argument("--limit", type=int, default=24)
    inspect.add_argument("--tile-size", type=int, default=220)
    inspect.set_defaults(func=handlers.inspect_predictions)

    benchmark = subparsers.add_parser("benchmark-baseline", help="Run a small labeled benchmark subset and write visual diagnostics")
    benchmark.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders"))
    benchmark.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    benchmark.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    benchmark.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmark"))
    benchmark.add_argument("--samples-per-view", type=int, default=3)
    benchmark.add_argument("--top-k", type=int, default=5)
    benchmark.add_argument("--inspect-top-n", type=int, default=2)
    benchmark.add_argument("--seed", type=int, default=7)
    benchmark.add_argument("--visual-limit", type=int, default=16)
    benchmark.set_defaults(func=handlers.benchmark_baseline)


def _add_debug_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    view_benchmark = subparsers.add_parser("view-benchmark", help="Check whether a query aligns best with the correct rendered view of its true STEP")
    view_benchmark.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders"))
    view_benchmark.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    view_benchmark.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    view_benchmark.add_argument("--output-dir", type=Path, default=Path("artifacts/view_benchmark"))
    view_benchmark.add_argument("--samples-per-view", type=int, default=3)
    view_benchmark.add_argument("--seed", type=int, default=7)
    view_benchmark.add_argument("--visual-limit", type=int, default=16)
    view_benchmark.set_defaults(func=handlers.view_benchmark)

    mapping = subparsers.add_parser("analyze-view-mapping", help="Analyze possible view-label remappings from a view benchmark result")
    mapping.add_argument("--rows-input", type=Path, default=Path("artifacts/view_benchmark/view_benchmark_rows.json"))
    mapping.add_argument("--output", type=Path, default=Path("artifacts/view_benchmark/view_mapping_analysis.json"))
    mapping.add_argument("--top-n", type=int, default=10)
    mapping.set_defaults(func=handlers.analyze_view_mapping)

    debug = subparsers.add_parser("debug-samples", help="Export a few known query/true-render/top-pred examples with step paths and ground-truth metadata")
    debug.add_argument("--rows-input", type=Path, default=Path("artifacts/view_benchmark/view_benchmark_rows.json"))
    debug.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    debug.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    debug.add_argument("--step-dir", type=Path, default=Path("step_files"))
    debug.add_argument("--output-dir", type=Path, default=Path("artifacts/sample_debug"))
    debug.add_argument("--limit", type=int, default=6)
    debug.add_argument("--mode", type=str, default="mixed", choices=["best", "worst", "mixed"])
    debug.add_argument("--pngs", nargs="*", default=None)
    debug.set_defaults(func=handlers.debug_samples)

    case_pack = subparsers.add_parser("debug-case-pack", help="Export per-case packs with the query, all true-step renders, and both model picks")
    case_pack.add_argument("--pngs", nargs="+", required=True)
    case_pack.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    case_pack.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    case_pack.add_argument("--step-dir", type=Path, default=Path("step_files"))
    case_pack.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders_aligned_fixed"))
    case_pack.add_argument("--classical-details", type=Path, default=Path("artifacts/predictions/baseline_aligned_fixed_details.json"))
    case_pack.add_argument("--dino-details", type=Path, default=Path("artifacts/predictions/dino_details.json"))
    case_pack.add_argument("--output-dir", type=Path, default=Path("artifacts/case_packs"))
    case_pack.set_defaults(func=handlers.debug_case_pack)


def _add_dino_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    dino_embed = subparsers.add_parser("build-dino-embeddings", help="Build DINOv2 image embeddings and save them as a compressed archive")
    dino_embed.add_argument("--image-dir", type=Path, required=True)
    dino_embed.add_argument("--output", type=Path, required=True)
    dino_embed.add_argument("--model-name", type=str, default="facebook/dinov2-base")
    dino_embed.add_argument("--batch-size", type=int, default=16)
    dino_embed.add_argument("--device", type=str, default=None)
    dino_embed.set_defaults(func=handlers.build_dino_embeddings)

    dino_predict = subparsers.add_parser("predict-dino", help="Predict STEP matches using DINOv2 retrieval over rendered references")
    dino_predict.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders_aligned_fixed"))
    dino_predict.add_argument("--reference-archive", type=Path, default=Path("artifacts/features/dino_reference_embeddings.npz"))
    dino_predict.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    dino_predict.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    dino_predict.add_argument("--output", type=Path, default=Path("artifacts/predictions/dino_solution.json"))
    dino_predict.add_argument("--bonus-output", type=Path, default=Path("artifacts/predictions/dino_bonus_projection.json"))
    dino_predict.add_argument("--details-output", type=Path, default=Path("artifacts/predictions/dino_details.json"))
    dino_predict.add_argument("--metrics-output", type=Path, default=Path("artifacts/predictions/dino_metrics.json"))
    dino_predict.add_argument("--model-name", type=str, default="facebook/dinov2-base")
    dino_predict.add_argument("--batch-size", type=int, default=16)
    dino_predict.add_argument("--device", type=str, default=None)
    dino_predict.add_argument("--top-k", type=int, default=5)
    dino_predict.add_argument("--inspect-top-n", type=int, default=2)
    dino_predict.set_defaults(func=handlers.predict_with_dino)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="step-match", description="STEP-to-PNG matching pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_prepare_reference(subparsers)
    _add_baseline_commands(subparsers)
    _add_debug_commands(subparsers)
    _add_dino_commands(subparsers)
    return parser
