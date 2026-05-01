from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence

from step_match.reference import parse_reference_name


CANONICAL_VIEWS = ("front", "back", "left", "right", "top", "bottom", "iso")
ORTHO_VIEWS = ("front", "back", "left", "right", "top", "bottom")


@dataclass(frozen=True)
class MappingResult:
    mapping_name: str
    mapping: Dict[str, str]
    count: int
    top1_accuracy: float
    top2_accuracy: float
    mrr: float
    confusion: Dict[str, Dict[str, int]]


def _compute_metrics(rows: Sequence[Mapping[str, object]], mapping: Mapping[str, str]) -> MappingResult:
    total = 0
    top1 = 0
    top2 = 0
    rr = 0.0
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        truth_view = str(row["truth_view"])
        if truth_view not in CANONICAL_VIEWS:
            continue
        total += 1
        remapped_scores = []
        for candidate in row["view_scores"]:
            predicted = _base_view_name(str(candidate["view_name"]))
            remapped = mapping.get(predicted, predicted)
            remapped_scores.append((remapped, float(candidate["score"])))
        remapped_scores.sort(key=lambda item: item[1], reverse=True)

        ranked_views = []
        seen = set()
        for view_name, _ in remapped_scores:
            if view_name in seen:
                continue
            seen.add(view_name)
            ranked_views.append(view_name)

        predicted_view = ranked_views[0]
        confusion[truth_view][predicted_view] += 1
        if predicted_view == truth_view:
            top1 += 1
        try:
            truth_rank = ranked_views.index(truth_view) + 1
        except ValueError:
            truth_rank = None
        if truth_rank is not None:
            if truth_rank <= 2:
                top2 += 1
            rr += 1.0 / truth_rank

    denom = max(total, 1)
    name = ",".join(f"{k}->{v}" for k, v in mapping.items() if k != v) or "identity"
    return MappingResult(
        mapping_name=name,
        mapping=dict(mapping),
        count=total,
        top1_accuracy=top1 / denom,
        top2_accuracy=top2 / denom,
        mrr=rr / denom,
        confusion={k: dict(v) for k, v in sorted(confusion.items())},
    )


def _base_view_name(view_name: str) -> str:
    try:
        _, _, base_view = parse_reference_name(Path(f"shape__{view_name}.png"))
        return base_view
    except Exception:
        return view_name


def candidate_mappings() -> list[Dict[str, str]]:
    mappings: list[Dict[str, str]] = []
    identity = {view: view for view in CANONICAL_VIEWS}
    mappings.append(identity)

    flip_pairs = [
        (),
        (("front", "back"),),
        (("left", "right"),),
        (("top", "bottom"),),
        (("front", "back"), ("left", "right")),
        (("front", "back"), ("top", "bottom")),
        (("left", "right"), ("top", "bottom")),
        (("front", "back"), ("left", "right"), ("top", "bottom")),
    ]
    for pair_set in flip_pairs[1:]:
        mapping = dict(identity)
        for a, b in pair_set:
            mapping[a] = b
            mapping[b] = a
        mappings.append(mapping)

    for perm in itertools.permutations(ORTHO_VIEWS):
        mapping = {source: target for source, target in zip(ORTHO_VIEWS, perm)}
        mapping["iso"] = "iso"
        mappings.append(mapping)

    unique: list[Dict[str, str]] = []
    seen = set()
    for mapping in mappings:
        key = tuple((view, mapping[view]) for view in CANONICAL_VIEWS)
        if key in seen:
            continue
        seen.add(key)
        unique.append(mapping)
    return unique


def evaluate_candidate_mappings(rows: Sequence[Mapping[str, object]]) -> list[MappingResult]:
    results = [_compute_metrics(rows, mapping) for mapping in candidate_mappings()]
    results.sort(key=lambda item: (item.top1_accuracy, item.top2_accuracy, item.mrr), reverse=True)
    return results
