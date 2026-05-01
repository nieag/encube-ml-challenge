from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from step_match.benchmark import (
    build_case_pack_manifest,
    build_sample_debug_manifest,
    run_benchmark_subset,
    run_true_step_view_benchmark,
    select_sample_debug_rows,
    select_benchmark_subset,
    write_case_pack_artifacts,
    write_benchmark_visuals,
    write_sample_debug_sheet,
    write_view_benchmark_visuals,
)
from step_match.dataset import CANONICAL_VIEWS, ensure_dir, maybe_ground_truth, png_files
from step_match.embedding import (
    DINOv2Embedder,
    cosine_similarity,
    load_embedding_archive,
    save_embedding_archive,
)
from step_match.evaluation import PredictionResult, evaluate_predictions
from step_match.reference import build_query_item, build_reference_items, parse_reference_name, prepare_reference_renders
from step_match.rendering import CadQueryRenderer
from step_match.retrieval import collapse_by_step, retrieve
from step_match.view_mapping import evaluate_candidate_mappings
from step_match.visualization import (
    build_inspection_records,
    select_records_for_visualization,
    write_inspection_contact_sheet,
)

console = Console()


def _write_bonus_projection_output(
    predictions: list[PredictionResult],
    output_path: Path | None,
) -> None:
    if output_path is None:
        return

    def base_projection(view_name: str) -> str:
        try:
            _, _, base_view = parse_reference_name(Path(f"shape__{view_name}.png"))
            return base_view
        except ValueError:
            return view_name

    payload = {
        prediction.png_filename: {
            "step_file": prediction.predicted_step,
            "projection": base_projection(prediction.predicted_view),
        }
        for prediction in predictions
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    console.print(f"Wrote bonus projection output to {output_path}")


def _prepare_reference(args: argparse.Namespace) -> None:
    render_modes = list(args.render_modes)
    if any(mode.startswith("svg_") for mode in render_modes) and "wireframe" not in render_modes:
        render_modes.append("wireframe")
    renderers = [
        CadQueryRenderer(
            image_size=args.image_size,
            line_thickness=args.line_thickness,
            view_preset=args.view_preset,
            render_mode=render_mode,
        )
        for render_mode in render_modes
    ]
    output_dir = ensure_dir(args.output_dir)
    selected_steps = (
        [args.step_dir / name for name in args.step_files]
        if args.step_files
        else list(args.step_dir.glob("*.step"))
    )
    view_variants_per_view = 1 + (4 if args.rotation_jitter_deg > 0 else 0)
    image_variants_per_view = 1 + (1 if args.include_clean_binary_variant else 0)
    inplane_rotations = [int(angle) % 360 for angle in args.inplane_rotations]
    total = (
        len(selected_steps)
        * len(args.views)
        * view_variants_per_view
        * image_variants_per_view
        * len(inplane_rotations)
        * len(renderers)
    )
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Rendering references", total=total)

        def advance(step_path: Path, view_name: str, output_path: Path) -> None:
            progress.update(
                task_id,
                advance=1,
                description=f"Rendering {step_path.name} [{view_name}]",
            )

        prepare_reference_renders(
            step_dir=args.step_dir,
            output_dir=output_dir,
            renderers=renderers,
            views=args.views,
            step_paths=selected_steps,
            progress=advance,
            rotation_jitter_deg=args.rotation_jitter_deg,
            inplane_rotations=inplane_rotations,
            include_clean_binary_variant=args.include_clean_binary_variant,
            jobs=args.jobs,
            per_render_timeout_sec=args.per_render_timeout_sec,
        )
    console.print(f"Wrote reference renders to {output_dir}")


def _evaluate_baseline(args: argparse.Namespace) -> None:
    references = build_reference_items(args.reference_dir)
    gt = maybe_ground_truth(args.ground_truth)
    predictions = []
    solution = {}
    details = {}
    query_paths = png_files(args.png_dir)
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Evaluating baseline", total=len(query_paths))
        for png_path in query_paths:
            query = build_query_item(png_path)
            ranked = collapse_by_step(retrieve(query, references, top_k=args.top_k * 4))
            top_k = ranked[: args.top_k]
            best = top_k[0]
            predictions.append(
                PredictionResult(
                    png_filename=png_path.name,
                    predicted_step=best.step_file,
                    predicted_view=best.view_name,
                    score=best.score,
                    top_k=top_k,
                )
            )
            solution[png_path.name] = best.step_file
            details[png_path.name] = {
                "predicted_step": best.step_file,
                "predicted_view": best.view_name,
                "score": best.score,
                "top_contenders": [
                    {
                        "rank": idx + 1,
                        "step_file": item.step_file,
                        "view_name": item.view_name,
                        "score": item.score,
                        "image_path": str(item.image_path),
                    }
                    for idx, item in enumerate(top_k[: max(args.inspect_top_n, 2)])
                ],
            }
            progress.update(
                task_id,
                advance=1,
                description=f"Evaluating {png_path.name}",
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(solution, indent=2, sort_keys=True))
    console.print(f"Wrote predictions to {args.output}")
    _write_bonus_projection_output(predictions, args.bonus_output)
    if args.details_output is not None:
        args.details_output.parent.mkdir(parents=True, exist_ok=True)
        args.details_output.write_text(json.dumps(details, indent=2, sort_keys=True))
        console.print(f"Wrote contender details to {args.details_output}")

    if gt is not None:
        metrics = evaluate_predictions(predictions, gt)
        table = Table(title="Baseline Metrics")
        table.add_column("Metric")
        table.add_column("Value")
        for key, value in metrics["overall"].items():
            table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
        console.print(table)
        if args.metrics_output is not None:
            args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_output.write_text(json.dumps(metrics, indent=2, sort_keys=True))
            console.print(f"Wrote metrics to {args.metrics_output}")


def _inspect_predictions(args: argparse.Namespace) -> None:
    details = json.loads(args.details_input.read_text())
    ground_truth = maybe_ground_truth(args.ground_truth)
    records = build_inspection_records(details, ground_truth)
    selected = select_records_for_visualization(records, limit=args.limit)
    write_inspection_contact_sheet(
        selected,
        query_dir=args.png_dir,
        output_path=args.output,
        tile_size=(args.tile_size, args.tile_size),
    )
    console.print(f"Wrote inspection contact sheet to {args.output}")


def _benchmark_baseline(args: argparse.Namespace) -> None:
    references = build_reference_items(args.reference_dir)
    ground_truth = maybe_ground_truth(args.ground_truth)
    if ground_truth is None:
        raise ValueError("Benchmark mode requires ground truth")

    benchmark_entries = select_benchmark_subset(
        ground_truth=ground_truth,
        samples_per_view=args.samples_per_view,
        seed=args.seed,
    )
    run = run_benchmark_subset(
        png_dir=args.png_dir,
        references=references,
        benchmark_entries=benchmark_entries,
        top_k=args.top_k,
        inspect_top_n=args.inspect_top_n,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "selected_queries.json").write_text(
        json.dumps(run.selected_pngs, indent=2)
    )
    (args.output_dir / "benchmark_details.json").write_text(
        json.dumps(run.details, indent=2, sort_keys=True)
    )
    (args.output_dir / "benchmark_metrics.json").write_text(
        json.dumps(run.metrics, indent=2, sort_keys=True)
    )
    solution = {
        prediction.png_filename: prediction.predicted_step
        for prediction in run.predictions
    }
    (args.output_dir / "benchmark_solution.json").write_text(
        json.dumps(solution, indent=2, sort_keys=True)
    )
    write_benchmark_visuals(
        details=run.details,
        ground_truth={entry.png_filename: entry for entry in benchmark_entries},
        png_dir=args.png_dir,
        reference_dir=args.reference_dir,
        output_path=args.output_dir / "benchmark_contact_sheet.png",
        debug_output_path=args.output_dir / "benchmark_normalized_debug_sheet.png",
        limit=args.visual_limit,
    )

    table = Table(title="Benchmark Metrics")
    table.add_column("Metric")
    table.add_column("Value")
    for key, value in run.metrics["overall"].items():
        table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
    console.print(table)
    console.print(f"Wrote benchmark artifacts to {args.output_dir}")


def _view_benchmark(args: argparse.Namespace) -> None:
    references = build_reference_items(args.reference_dir)
    ground_truth = maybe_ground_truth(args.ground_truth)
    if ground_truth is None:
        raise ValueError("View benchmark requires ground truth")

    benchmark_entries = select_benchmark_subset(
        ground_truth=ground_truth,
        samples_per_view=args.samples_per_view,
        seed=args.seed,
    )
    run = run_true_step_view_benchmark(
        png_dir=args.png_dir,
        references=references,
        benchmark_entries=benchmark_entries,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "view_selected_queries.json").write_text(
        json.dumps([entry.png_filename for entry in benchmark_entries], indent=2)
    )
    (args.output_dir / "view_benchmark_rows.json").write_text(
        json.dumps(run.rows, indent=2, sort_keys=True)
    )
    (args.output_dir / "view_benchmark_metrics.json").write_text(
        json.dumps(run.metrics, indent=2, sort_keys=True)
    )
    write_view_benchmark_visuals(
        rows=run.rows,
        png_dir=args.png_dir,
        output_path=args.output_dir / "view_benchmark_sheet.png",
        true_pair_output_path=args.output_dir / "view_true_pairs_sheet.png",
        limit=args.visual_limit,
    )

    table = Table(title="View Benchmark Metrics")
    table.add_column("Metric")
    table.add_column("Value")
    for key, value in run.metrics.items():
        if key == "confusion":
            continue
        table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
    console.print(table)
    console.print(f"Wrote view benchmark artifacts to {args.output_dir}")


def _analyze_view_mapping(args: argparse.Namespace) -> None:
    rows = json.loads(args.rows_input.read_text())
    results = evaluate_candidate_mappings(rows)
    top_results = results[: args.top_n]
    payload = [
        {
            "mapping_name": result.mapping_name,
            "mapping": result.mapping,
            "count": result.count,
            "top1_accuracy": result.top1_accuracy,
            "top2_accuracy": result.top2_accuracy,
            "mrr": result.mrr,
            "confusion": result.confusion,
        }
        for result in top_results
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))

    table = Table(title="View Mapping Analysis")
    table.add_column("Rank")
    table.add_column("Mapping")
    table.add_column("Top-1")
    table.add_column("Top-2")
    table.add_column("MRR")
    for idx, result in enumerate(top_results, start=1):
        table.add_row(
            str(idx),
            result.mapping_name,
            f"{result.top1_accuracy:.4f}",
            f"{result.top2_accuracy:.4f}",
            f"{result.mrr:.4f}",
        )
    console.print(table)
    console.print(f"Wrote mapping analysis to {args.output}")


def _debug_samples(args: argparse.Namespace) -> None:
    rows = json.loads(args.rows_input.read_text())
    ground_truth = maybe_ground_truth(args.ground_truth)
    if ground_truth is None:
        raise ValueError("Debug samples requires ground truth")

    if args.pngs:
        wanted = set(args.pngs)
        selected = [row for row in rows if row["png_filename"] in wanted]
    else:
        selected = select_sample_debug_rows(rows, limit=args.limit, mode=args.mode)
    manifest = build_sample_debug_manifest(selected, ground_truth, args.step_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sample_debug_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    write_sample_debug_sheet(
        selected,
        query_dir=args.png_dir,
        output_path=args.output_dir / "sample_debug_sheet.png",
    )
    console.print(f"Wrote sample debug artifacts to {args.output_dir}")


def _debug_case_pack(args: argparse.Namespace) -> None:
    ground_truth = maybe_ground_truth(args.ground_truth)
    if ground_truth is None:
        raise ValueError("Debug case pack requires ground truth")

    classical_details = json.loads(args.classical_details.read_text())
    dino_details = json.loads(args.dino_details.read_text())
    manifest = build_case_pack_manifest(
        png_filenames=args.pngs,
        ground_truth=ground_truth,
        classical_details=classical_details,
        dino_details=dino_details,
        reference_dir=args.reference_dir,
        step_dir=args.step_dir,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "case_pack_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    write_case_pack_artifacts(
        manifest=manifest,
        query_dir=args.png_dir,
        output_dir=args.output_dir,
    )
    console.print(f"Wrote case pack artifacts to {args.output_dir}")


def _build_dino_embeddings(args: argparse.Namespace) -> None:
    image_paths = png_files(args.image_dir)
    embedder = DINOv2Embedder(model_name=args.model_name, batch_size=args.batch_size, device=args.device)
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Encoding images with DINOv2", total=len(image_paths))
        records = []
        for start in range(0, len(image_paths), args.batch_size):
            batch_paths = image_paths[start : start + args.batch_size]
            records.extend(embedder.encode_many(batch_paths))
            progress.update(task_id, advance=len(batch_paths), description=f"Encoding {batch_paths[-1].name}")
    save_embedding_archive(records, args.output, model_name=embedder.model_name)
    console.print(f"Wrote {len(records)} DINOv2 embeddings to {args.output}")


def _predict_with_dino(args: argparse.Namespace) -> None:
    if args.reference_archive is not None and args.reference_archive.exists():
        reference_records, model_name = load_embedding_archive(args.reference_archive)
        embedder = DINOv2Embedder(model_name=model_name, batch_size=args.batch_size, device=args.device)
    else:
        reference_paths = png_files(args.reference_dir)
        embedder = DINOv2Embedder(model_name=args.model_name, batch_size=args.batch_size, device=args.device)
        reference_records = embedder.encode_many(reference_paths)
        if args.reference_archive is not None:
            save_embedding_archive(reference_records, args.reference_archive, model_name=embedder.model_name)

    query_paths = png_files(args.png_dir)
    gt = maybe_ground_truth(args.ground_truth)
    predictions = []
    solution = {}
    details = {}

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Retrieving with DINOv2", total=len(query_paths))
        for query_path in query_paths:
            query_embedding = embedder.encode_path(query_path)
            scored = []
            for record in reference_records:
                score = cosine_similarity(query_embedding, record.embedding)
                step_file, full_view_name, _ = parse_reference_name(record.image_path)
                scored.append(
                    {
                        "step_file": step_file,
                        "view_name": full_view_name,
                        "score": score,
                        "image_path": str(record.image_path),
                    }
                )
            scored.sort(key=lambda item: float(item["score"]), reverse=True)
            best_by_step = {}
            for item in scored:
                current = best_by_step.get(item["step_file"])
                if current is None or float(item["score"]) > float(current["score"]):
                    best_by_step[item["step_file"]] = item
            top_matches = sorted(best_by_step.values(), key=lambda item: float(item["score"]), reverse=True)[: args.top_k]
            best = top_matches[0]
            solution[query_path.name] = best["step_file"]
            predictions.append(
                PredictionResult(
                    png_filename=query_path.name,
                    predicted_step=best["step_file"],
                    predicted_view=best["view_name"],
                    score=float(best["score"]),
                    top_k=[
                        type(
                            "Match",
                            (),
                            {
                                "step_file": item["step_file"],
                                "view_name": item["view_name"],
                                "score": float(item["score"]),
                                "image_path": Path(item["image_path"]),
                            },
                        )()
                        for item in top_matches
                    ],
                )
            )
            details[query_path.name] = {
                "predicted_step": best["step_file"],
                "predicted_view": best["view_name"],
                "score": float(best["score"]),
                "top_contenders": [
                    {
                        "rank": idx + 1,
                        "step_file": item["step_file"],
                        "view_name": item["view_name"],
                        "score": float(item["score"]),
                        "image_path": item["image_path"],
                    }
                    for idx, item in enumerate(top_matches[: max(args.inspect_top_n, 2)])
                ],
            }
            progress.update(task_id, advance=1, description=f"Retrieving {query_path.name}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(solution, indent=2, sort_keys=True))
    console.print(f"Wrote DINOv2 predictions to {args.output}")
    _write_bonus_projection_output(predictions, args.bonus_output)
    if args.details_output is not None:
        args.details_output.parent.mkdir(parents=True, exist_ok=True)
        args.details_output.write_text(json.dumps(details, indent=2, sort_keys=True))
        console.print(f"Wrote DINOv2 contender details to {args.details_output}")
    if gt is not None:
        metrics = evaluate_predictions(predictions, gt)
        if args.metrics_output is not None:
            args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_output.write_text(json.dumps(metrics, indent=2, sort_keys=True))
            console.print(f"Wrote DINOv2 metrics to {args.metrics_output}")
        table = Table(title="DINOv2 Metrics")
        table.add_column("Metric")
        table.add_column("Value")
        for key, value in metrics["overall"].items():
            table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
        console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="step-match", description="STEP-to-PNG matching pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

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
    prepare.set_defaults(func=_prepare_reference)

    baseline = subparsers.add_parser("evaluate-baseline", help="Run deterministic retrieval over rendered references")
    baseline.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders"))
    baseline.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    baseline.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    baseline.add_argument("--output", type=Path, default=Path("artifacts/predictions/baseline_solution.json"))
    baseline.add_argument(
        "--bonus-output",
        type=Path,
        default=Path("artifacts/predictions/baseline_bonus_projection.json"),
    )
    baseline.add_argument("--top-k", type=int, default=5)
    baseline.add_argument(
        "--details-output",
        type=Path,
        default=Path("artifacts/predictions/baseline_details.json"),
    )
    baseline.add_argument(
        "--metrics-output",
        type=Path,
        default=Path("artifacts/predictions/baseline_metrics.json"),
    )
    baseline.add_argument("--inspect-top-n", type=int, default=2)
    baseline.set_defaults(func=_evaluate_baseline)

    inspect = subparsers.add_parser("inspect-predictions", help="Create a visual contact sheet of query images and top matches")
    inspect.add_argument("--details-input", type=Path, required=True)
    inspect.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    inspect.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    inspect.add_argument("--output", type=Path, default=Path("artifacts/reports/inspection_sheet.png"))
    inspect.add_argument("--limit", type=int, default=24)
    inspect.add_argument("--tile-size", type=int, default=220)
    inspect.set_defaults(func=_inspect_predictions)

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
    benchmark.set_defaults(func=_benchmark_baseline)

    view_benchmark = subparsers.add_parser("view-benchmark", help="Check whether a query aligns best with the correct rendered view of its true STEP")
    view_benchmark.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders"))
    view_benchmark.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    view_benchmark.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    view_benchmark.add_argument("--output-dir", type=Path, default=Path("artifacts/view_benchmark"))
    view_benchmark.add_argument("--samples-per-view", type=int, default=3)
    view_benchmark.add_argument("--seed", type=int, default=7)
    view_benchmark.add_argument("--visual-limit", type=int, default=16)
    view_benchmark.set_defaults(func=_view_benchmark)

    mapping = subparsers.add_parser("analyze-view-mapping", help="Analyze possible view-label remappings from a view benchmark result")
    mapping.add_argument("--rows-input", type=Path, default=Path("artifacts/view_benchmark/view_benchmark_rows.json"))
    mapping.add_argument("--output", type=Path, default=Path("artifacts/view_benchmark/view_mapping_analysis.json"))
    mapping.add_argument("--top-n", type=int, default=10)
    mapping.set_defaults(func=_analyze_view_mapping)

    debug = subparsers.add_parser("debug-samples", help="Export a few known query/true-render/top-pred examples with step paths and ground-truth metadata")
    debug.add_argument("--rows-input", type=Path, default=Path("artifacts/view_benchmark/view_benchmark_rows.json"))
    debug.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    debug.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    debug.add_argument("--step-dir", type=Path, default=Path("step_files"))
    debug.add_argument("--output-dir", type=Path, default=Path("artifacts/sample_debug"))
    debug.add_argument("--limit", type=int, default=6)
    debug.add_argument("--mode", type=str, default="mixed", choices=["best", "worst", "mixed"])
    debug.add_argument("--pngs", nargs="*", default=None)
    debug.set_defaults(func=_debug_samples)

    case_pack = subparsers.add_parser("debug-case-pack", help="Export per-case packs with the query, all true-step renders, and both model picks")
    case_pack.add_argument("--pngs", nargs="+", required=True)
    case_pack.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    case_pack.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    case_pack.add_argument("--step-dir", type=Path, default=Path("step_files"))
    case_pack.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders_aligned_fixed"))
    case_pack.add_argument("--classical-details", type=Path, default=Path("artifacts/predictions/baseline_aligned_fixed_details.json"))
    case_pack.add_argument("--dino-details", type=Path, default=Path("artifacts/predictions/dino_details.json"))
    case_pack.add_argument("--output-dir", type=Path, default=Path("artifacts/case_packs"))
    case_pack.set_defaults(func=_debug_case_pack)

    dino_embed = subparsers.add_parser("build-dino-embeddings", help="Build DINOv2 image embeddings and save them as a compressed archive")
    dino_embed.add_argument("--image-dir", type=Path, required=True)
    dino_embed.add_argument("--output", type=Path, required=True)
    dino_embed.add_argument("--model-name", type=str, default="facebook/dinov2-base")
    dino_embed.add_argument("--batch-size", type=int, default=16)
    dino_embed.add_argument("--device", type=str, default=None)
    dino_embed.set_defaults(func=_build_dino_embeddings)

    dino_predict = subparsers.add_parser("predict-dino", help="Predict STEP matches using DINOv2 retrieval over rendered references")
    dino_predict.add_argument("--reference-dir", type=Path, default=Path("artifacts/reference_renders_aligned_fixed"))
    dino_predict.add_argument("--reference-archive", type=Path, default=Path("artifacts/features/dino_reference_embeddings.npz"))
    dino_predict.add_argument("--png-dir", type=Path, default=Path("rendered_views"))
    dino_predict.add_argument("--ground-truth", type=Path, default=Path("ground_truth.json"))
    dino_predict.add_argument("--output", type=Path, default=Path("artifacts/predictions/dino_solution.json"))
    dino_predict.add_argument(
        "--bonus-output",
        type=Path,
        default=Path("artifacts/predictions/dino_bonus_projection.json"),
    )
    dino_predict.add_argument("--details-output", type=Path, default=Path("artifacts/predictions/dino_details.json"))
    dino_predict.add_argument("--metrics-output", type=Path, default=Path("artifacts/predictions/dino_metrics.json"))
    dino_predict.add_argument("--model-name", type=str, default="facebook/dinov2-base")
    dino_predict.add_argument("--batch-size", type=int, default=16)
    dino_predict.add_argument("--device", type=str, default=None)
    dino_predict.add_argument("--top-k", type=int, default=5)
    dino_predict.add_argument("--inspect-top-n", type=int, default=2)
    dino_predict.set_defaults(func=_predict_with_dino)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
