from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass


APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from algorithm_interface import AlgorithmParams  # noqa: E402
from algorithms import MyCarLineFitAlgorithm  # noqa: E402
from image_io import adapt_image, list_bmp_files, load_bmp_gray  # noqa: E402


@dataclass
class FrameScore:
    name: str
    mae: float
    middle_mae: float
    near_mae: float
    maximum: int
    points: int


def dense_points(points: dict[str, int]) -> dict[int, int]:
    ordered = sorted((int(row), int(x)) for row, x in points.items())
    if len(ordered) < 2:
        return dict(ordered)
    dense: dict[int, int] = {}
    for (row0, x0), (row1, x1) in zip(ordered, ordered[1:]):
        span = row1 - row0
        if span <= 0:
            continue
        for row in range(row0, row1):
            ratio = (row - row0) / span
            dense[row] = round(x0 + (x1 - x0) * ratio)
    dense[ordered[-1][0]] = ordered[-1][1]
    return dense


def mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else math.nan


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def evaluate(annotation_path: str) -> tuple[
    list[FrameScore], list[int], list[int], list[int], list[int], int, int, list[int], list[int]
]:
    with open(annotation_path, "r", encoding="utf-8") as f:
        annotations = json.load(f).get("frames", {})
    if not annotations:
        raise ValueError("标注文件中没有有效帧")

    normalized = {os.path.normcase(os.path.abspath(path)): points for path, points in annotations.items()}
    groups: dict[str, list[str]] = {}
    for path in normalized:
        groups.setdefault(os.path.dirname(path), []).append(path)

    params = AlgorithmParams()
    scores: list[FrameScore] = []
    all_errors: list[int] = []
    far_errors: list[int] = []
    middle_errors: list[int] = []
    near_errors: list[int] = []
    processed = 0
    valid = 0
    deviation_deltas: list[int] = []
    temporal_deltas: list[int] = []
    for group in sorted(groups):
        algorithm = MyCarLineFitAlgorithm()
        previous_deviation: int | None = None
        previous_center: list[int] | None = None
        for path in list_bmp_files(group):
            loaded = load_bmp_gray(path)
            normal = adapt_image(loaded.gray, "stretch", params.image_width, 70)
            gray = [row[::-1] for row in normal[::-1]]
            result = algorithm.process(gray, params)
            processed += 1
            valid += int(result.line_valid)
            if previous_deviation is not None:
                deviation_deltas.append(abs(result.deviation - previous_deviation))
            if previous_center is not None:
                temporal_deltas.append(max(abs(a - b) for a, b in zip(result.center_line, previous_center)))
            previous_deviation = result.deviation
            previous_center = result.center_line
            key = os.path.normcase(os.path.abspath(path))
            if key not in normalized:
                continue
            label = dense_points(normalized[key])
            errors = [abs(result.center_line[row] - x) for row, x in label.items() if 0 <= row < result.height]
            far = [abs(result.center_line[row] - x) for row, x in label.items() if 0 <= row < 40]
            middle = [abs(result.center_line[row] - x) for row, x in label.items() if 40 <= row < 80]
            near = [abs(result.center_line[row] - x) for row, x in label.items() if 80 <= row < 120]
            if not errors:
                continue
            all_errors.extend(errors)
            far_errors.extend(far)
            middle_errors.extend(middle)
            near_errors.extend(near)
            scores.append(FrameScore(
                name=os.path.basename(path),
                mae=mean(errors),
                middle_mae=mean(middle),
                near_mae=mean(near),
                maximum=max(errors),
                points=len(errors),
            ))
    return (
        scores, all_errors, far_errors, middle_errors, near_errors,
        processed, valid, deviation_deltas, temporal_deltas,
    )


def format_value(value: float) -> str:
    return "--" if math.isnan(value) else f"{value:.2f}"


def contiguous_batches(scores: list[FrameScore]) -> list[list[FrameScore]]:
    numbered: list[tuple[int, FrameScore]] = []
    for score in scores:
        stem = os.path.splitext(score.name)[0]
        if stem.isdigit():
            numbered.append((int(stem), score))
    numbered.sort(key=lambda item: item[0])
    batches: list[list[FrameScore]] = []
    for number, score in numbered:
        if not batches or number > int(os.path.splitext(batches[-1][-1].name)[0]) + 1:
            batches.append([])
        batches[-1].append(score)
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="评估算法中线与人工标注中线的误差")
    parser.add_argument(
        "--annotations",
        default=os.path.join(APP_DIR, "annotations", "centerline_annotations.json"),
    )
    parser.add_argument("--distance-gain", type=float)
    parser.add_argument("--apex-gain", type=float)
    args = parser.parse_args()
    if args.distance_gain is not None:
        line_fit_module.SINGLE_EDGE_DISTANCE_GAIN = args.distance_gain
    if args.apex_gain is not None:
        line_fit_module.SINGLE_EDGE_APEX_GAIN = args.apex_gain
    (
        scores, errors, far_errors, middle_errors, near_errors,
        processed, valid, deviation_deltas, temporal_deltas,
    ) = evaluate(args.annotations)
    print(f"frames={len(scores)} rows={len(errors)} mae={mean(errors):.2f} p95={percentile(errors, 0.95)} max={max(errors)}")
    print(
        f"far_mae={format_value(mean(far_errors))} far_p95={percentile(far_errors, 0.95)} "
        f"middle_mae={format_value(mean(middle_errors))} middle_p95={percentile(middle_errors, 0.95)} "
        f"near_mae={format_value(mean(near_errors))} near_p95={percentile(near_errors, 0.95)}"
    )
    print(
        f"regression={valid}/{processed} valid deviation_delta_mean={mean(deviation_deltas):.2f} "
        f"p95={percentile(deviation_deltas, 0.95)} max={max(deviation_deltas, default=0)} "
        f"center_temporal_max={max(temporal_deltas, default=0)}"
    )
    print("annotation_batches:")
    for batch in contiguous_batches(scores):
        rows = sum(score.points for score in batch)
        batch_mae = sum(score.mae * score.points for score in batch) / rows
        print(
            f"  {batch[0].name}-{batch[-1].name} frames={len(batch)} "
            f"mae={batch_mae:.2f} max={max(score.maximum for score in batch)}"
        )
    print("worst_frames:")
    for score in sorted(scores, key=lambda item: item.mae, reverse=True)[:12]:
        print(
            f"  {score.name:>10} mae={score.mae:6.2f} middle={format_value(score.middle_mae):>6} "
            f"near={format_value(score.near_mae):>6} max={score.maximum:3d} rows={score.points}"
        )


if __name__ == "__main__":
    main()
