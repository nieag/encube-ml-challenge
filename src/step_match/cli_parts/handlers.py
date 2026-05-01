from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.table import Table

from step_match.benchmark import (
    build_case_pack_manifest,
    build_sample_debug_manifest,
    run_benchmark_subset,
    run_true_step_view_benchmark,
    select_benchmark_subset,
    select_sample_debug_rows,
    write_benchmark_visuals,
    write_case_pack_artifacts,
    write_sample_debug_sheet,
    write_view_benchmark_visuals,
)
from step_match.cli_parts.common import console, make_progress, write_bonus_projection_output
from step_match.dataset import ensure_dir, maybe_ground_truth, png_files
from step_match.embedding import DINOv2Embedder, cosine_similarity, load_embedding_archive, save_embedding_archive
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


def prepare_reference(args: argparse.Namespace) -> None:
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
    with make_progress() as progress:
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


def prepare_section_aa(args: argparse.Namespace) -> None:
    args.views = ["section_aa"]
    prepare_reference(args)


def evaluate_baseline(args: argparse.Namespace) -> None:
    references = build_reference_items(args.reference_dir)
    gt = maybe_ground_truth(args.ground_truth)
    predictions = []
    solution = {}
    details = {}
    query_paths = png_files(args.png_dir)
    with make_progress() as progress:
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
    write_bonus_projection_output(predictions, args.bonus_output)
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


def inspect_predictions(args: argparse.Namespace) -> None:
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


def benchmark_baseline(args: argparse.Namespace) -> None:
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
    (args.output_dir / "selected_queries.json").write_text(json.dumps(run.selected_pngs, indent=2))
    (args.output_dir / "benchmark_details.json").write_text(json.dumps(run.details, indent=2, sort_keys=True))
    (args.output_dir / "benchmark_metrics.json").write_text(json.dumps(run.metrics, indent=2, sort_keys=True))
    solution = {prediction.png_filename: prediction.predicted_step for prediction in run.predictions}
    (args.output_dir / "benchmark_solution.json").write_text(json.dumps(solution, indent=2, sort_keys=True))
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


def view_benchmark(args: argparse.Namespace) -> None:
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
    (args.output_dir / "view_benchmark_rows.json").write_text(json.dumps(run.rows, indent=2, sort_keys=True))
    (args.output_dir / "view_benchmark_metrics.json").write_text(json.dumps(run.metrics, indent=2, sort_keys=True))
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


def analyze_view_mapping(args: argparse.Namespace) -> None:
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


def debug_samples(args: argparse.Namespace) -> None:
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
    (args.output_dir / "sample_debug_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    write_sample_debug_sheet(
        selected,
        query_dir=args.png_dir,
        output_path=args.output_dir / "sample_debug_sheet.png",
    )
    console.print(f"Wrote sample debug artifacts to {args.output_dir}")


def debug_case_pack(args: argparse.Namespace) -> None:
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
    (args.output_dir / "case_pack_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    write_case_pack_artifacts(
        manifest=manifest,
        query_dir=args.png_dir,
        output_dir=args.output_dir,
    )
    console.print(f"Wrote case pack artifacts to {args.output_dir}")


def build_dino_embeddings(args: argparse.Namespace) -> None:
    image_paths = png_files(args.image_dir)
    embedder = DINOv2Embedder(model_name=args.model_name, batch_size=args.batch_size, device=args.device)
    with make_progress() as progress:
        task_id = progress.add_task("Encoding images with DINOv2", total=len(image_paths))
        records = []
        for start in range(0, len(image_paths), args.batch_size):
            batch_paths = image_paths[start : start + args.batch_size]
            records.extend(embedder.encode_many(batch_paths))
            progress.update(task_id, advance=len(batch_paths), description=f"Encoding {batch_paths[-1].name}")
    save_embedding_archive(records, args.output, model_name=embedder.model_name)
    console.print(f"Wrote {len(records)} DINOv2 embeddings to {args.output}")


def predict_with_dino(args: argparse.Namespace) -> None:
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

    with make_progress() as progress:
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
    write_bonus_projection_output(predictions, args.bonus_output)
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
