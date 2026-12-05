"""Sweep ClipShots TRAIN thresholds from cached scores; no GPU inference."""

import argparse
import json
import time
from decimal import Decimal
from pathlib import Path

import numpy as np

from benchmark import embedding_cache_gpu as cache_io
from benchmark import evaluator


def threshold_grid(start, stop, step):
    if not all(value.is_finite() for value in (start, stop, step)) or step <= 0 or start > stop:
        raise ValueError("Use finite start <= stop and a positive step.")
    values = []
    for index in range(10002):
        current = start + index * step
        if current > stop:
            return values
        if index == 10001:
            break
        value = float(current)
        if not np.isfinite(value) or (values and value <= values[-1]):
            raise ValueError("Thresholds must be finite, distinct increasing floats.")
        values.append(value)
        if current == stop:
            return values
    raise ValueError("Use at most 10001 thresholds.")


def replay(frames, scores, threshold, min_frames):
    last_cut, cuts = int(frames[0]), []
    for frame in frames[1:][scores >= threshold]:
        if int(frame) - last_cut >= min_frames:
            last_cut = int(frame)
            cuts.append(last_cut)
    return cuts


def run_sweep(manifest, samples, cache, thresholds, min_frames):
    totals = [
        {
            tolerance: {kind: evaluator.EventMetrics() for kind in ("hard_cuts", "fades")}
            for tolerance in (0, 1)
        }
        for _ in thresholds
    ]
    hashes = {}
    for index, record in enumerate(manifest["videos"], 1):
        name = record["name"]
        frames, scores, hashes[name] = cache_io.load_cache(
            cache / f"{name}.npz", {"context": manifest["context"], "video": record}
        )
        for threshold, cell in zip(thresholds, totals, strict=True):
            cuts = replay(frames, scores, threshold, min_frames)
            for tolerance in (0, 1):
                result = evaluator.score_video(
                    cuts, samples[name].ground_truth, tolerance=tolerance, elapsed=0
                )
                for kind in ("hard_cuts", "fades"):
                    cell[tolerance][kind] += getattr(result, kind)
        print(f"[{index}/{len(manifest['videos'])}] replayed: {name}", flush=True)
    rows = [
        {
            "threshold": threshold,
            "tolerances": {
                str(tolerance): {kind: metric.to_dict() for kind, metric in cell[tolerance].items()}
                for tolerance in (0, 1)
            },
        }
        for threshold, cell in zip(thresholds, totals, strict=True)
    ]
    return rows, hashes


def sweep_command(args):
    started = time.perf_counter()
    if args.out.exists():
        raise FileExistsError(args.out)
    cache = args.cache_dir.resolve()
    manifest_path = args.manifest or cache / "manifest.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = document.get("manifest", document)
    samples, counts, exclusions, annotation_files = cache_io.training_data(
        args.dataset_dir.resolve()
    )
    if (
        manifest["split"] != "train"
        or manifest["context"]["format"] != 1
        or manifest["annotation_files"] != annotation_files
        or manifest["exclusions"] != exclusions
        or manifest["available_videos"] != len(samples)
    ):
        raise ValueError("Training inputs or cache format changed.")
    records = manifest["videos"]
    names = [record["name"] for record in records]
    if not names or len(names) != len(set(names)):
        raise ValueError("Empty or duplicate cache selection.")
    for record in records:
        name = record["name"]
        if cache_io.video_record(samples[name].video_file, counts[name]) != record:
            raise ValueError(f"Source video changed: {name}")
        if not (cache / f"{name}.npz").is_file():
            raise FileNotFoundError(f"Cache incomplete: {name}")
    hard = sum(len(samples[name].ground_truth.hard_cuts) for name in names)
    print(f"Train: {len(names)} videos, {hard} hard cuts; minimum={args.min_scene_len} frames.")
    if not hard:
        print("This selection has no hard cuts; it cannot establish recall/F1.")
    thresholds = threshold_grid(args.start, args.stop, args.step)
    rows, hashes = run_sweep(manifest, samples, cache, thresholds, args.min_scene_len)
    print("Threshold | Exact P / R / F1 (%) | ±1 P / R / F1 (%)")
    for row in rows:
        metrics = [row["tolerances"][str(t)]["hard_cuts"] for t in (0, 1)]
        values = [f"{m['precision']:.2f} / {m['recall']:.2f} / {m['f1']:.2f}" for m in metrics]
        print(f"{row['threshold']:.4f} | {' | '.join(values)}")
    output = {
        "manifest": manifest,
        "manifest_file_sha256": cache_io.sha256(manifest_path),
        "score_arrays_sha256": hashes,
        "min_scene_len_frames": args.min_scene_len,
        "grid": [str(args.start), str(args.stop), str(args.step)],
        "script_sha256": cache_io.sha256(Path(__file__)),
        "seconds": time.perf_counter() - started,
        "scoring_policy": "benchmark.evaluator.score_video; gradual matching first",
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Results: {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Optional historical run-*.json selection.")
    parser.add_argument("--min-scene-len", type=int, default=15, help="Frames.")
    parser.add_argument("--start", type=Decimal, default=Decimal("0"))
    parser.add_argument("--stop", type=Decimal, default=Decimal("2"))
    parser.add_argument("--step", type=Decimal, default=Decimal("0.05"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.min_scene_len < 0:
        parser.error("--min-scene-len must be nonnegative.")
    sweep_command(args)


if __name__ == "__main__":
    main()
