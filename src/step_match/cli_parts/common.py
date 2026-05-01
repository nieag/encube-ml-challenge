from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from step_match.evaluation import PredictionResult
from step_match.reference import parse_reference_name

console = Console()


def make_progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


def _base_projection(view_name: str) -> str:
    try:
        _, _, base_view = parse_reference_name(Path(f"shape__{view_name}.png"))
        return base_view
    except ValueError:
        return view_name


def write_bonus_projection_output(
    predictions: list[PredictionResult],
    output_path: Path | None,
) -> None:
    if output_path is None:
        return

    payload = {
        prediction.png_filename: {
            "step_file": prediction.predicted_step,
            "projection": _base_projection(prediction.predicted_view),
        }
        for prediction in predictions
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    console.print(f"Wrote bonus projection output to {output_path}")
