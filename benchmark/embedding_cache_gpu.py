"""Generate/resume batched CUDA embedding scores for ClipShots TRAIN."""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from scenedetect.backends import opencv as video_backend
from scenedetect.detectors import _embedding_models as models
from scenedetect.detectors import embedding_detector as embedding

from benchmark import dataset


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def training_data(root):
    annotations = json.loads((root / "annotations/train.json").read_text(encoding="utf-8"))
    names = (root / "video_lists/train.txt").read_text(encoding="utf-8").split()
    if not names or len(names) != len(set(names)):
        raise ValueError("Training list is empty or contains duplicates.")
    counts, exclusions = {}, []
    for name in names:
        path, annotation = root / "videos" / name, annotations[name]
        count = float(annotation["frame_num"])
        if not np.isfinite(count) or not count.is_integer() or count < 0:
            raise ValueError(f"Invalid frame count: {name}")
        if (
            name == "5186782609.mp4"
            and path.stat().st_size == 0
            and count == 0
            and annotation.get("transitions") == []
        ):
            exclusions.append(
                {"video": name, "reason": "Zero-byte training file; frame_num=0; no transitions."}
            )
            continue
        if count == 0 or path.stat().st_size == 0:
            raise ValueError(f"Unexpected empty training entry: {name}")
        counts[name] = int(count)
    if not counts:
        raise ValueError("No usable training videos.")
    samples = {
        sample.video_file.name: sample
        for sample in dataset.ClipShotsDataset(str(root), split="train")
        if sample.video_file.name in counts
    }
    if set(samples) != set(counts):
        raise ValueError("Training videos are missing.")
    hashes = {
        "train.json": sha256(root / "annotations/train.json"),
        "train.txt": sha256(root / "video_lists/train.txt"),
    }
    return samples, counts, exclusions, hashes


def video_record(path, count):
    stat = path.stat()
    return {"name": path.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "frames": count}


def load_cache(path, identity):
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(saved["metadata"].item())["identity"] != identity:
            raise ValueError(f"Incompatible cache: {path}")
        frames, scores = saved["frames"], saved["scores"]
    count = identity["video"]["frames"]
    if (
        count < 1
        or frames.dtype != np.int64
        or frames.shape != (count,)
        or not np.array_equal(frames, np.arange(count, dtype=np.int64))
        or scores.dtype != np.float64
        or scores.shape != (count - 1,)
        or not np.isfinite(scores).all()
    ):
        raise ValueError(f"Incomplete or invalid cache: {path}")
    digest = hashlib.sha256(frames.tobytes())
    digest.update(scores.tobytes())
    return frames, scores, digest.hexdigest()


def batches(path, batch_size, workers):
    with video_backend.VideoStreamCv2(str(path)) as video, ThreadPoolExecutor(workers) as pool:
        while True:
            numbers, raw = [], []
            for _ in range(batch_size):
                frame = video.read()
                if frame is False:
                    break
                position = video.position
                if position is None:
                    raise ValueError(f"Missing frame position: {path}")
                numbers.append(position.frame_number)
                raw.append(frame)
            if not raw:
                break
            # map receives only one finite batch and returns frames in input order.
            yield numbers, np.concatenate(list(pool.map(models._preprocess, raw)), axis=0)
        if video.decode_failures:
            raise ValueError(f"Decode failures: {path}")


def infer_batch(session, images):
    tokens = session.run(None, {session.get_inputs()[0].name: images})[0]
    if tokens.dtype != np.float32 or tokens.shape != (len(images), 257, 384):
        raise ValueError(f"Unexpected DINO output: {tokens.dtype}, {tokens.shape}")
    cls = tokens[:, 0, :].copy()
    if not np.isfinite(cls).all():
        raise ValueError("Non-finite CLS embeddings.")
    return cls


def cache_video(path, destination, identity, session, batch_size, workers):
    started = time.perf_counter()
    numbers, scores, previous = [], [], None
    # Exit order matters: join the pending next() before closing its generator.
    with closing(batches(path, batch_size, workers)) as source, ThreadPoolExecutor(1) as loader:
        pending = loader.submit(next, source, None)
        while (batch := pending.result()) is not None:
            pending = loader.submit(next, source, None)  # Prepare one batch ahead of CUDA.
            positions, images = batch
            numbers.extend(positions)
            for current in infer_batch(session, images):
                if previous is not None:
                    scores.append(embedding.cosine_distance(previous, current))
                previous = current
    record = identity["video"]
    frames, distances = np.asarray(numbers, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    if (
        not np.array_equal(frames, np.arange(record["frames"], dtype=np.int64))
        or distances.shape != (record["frames"] - 1,)
        or not np.isfinite(distances).all()
        or video_record(path, record["frames"]) != record
    ):
        raise ValueError(f"Frame count/order, scores, or source changed: {path}")
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(
            stream,
            frames=frames,
            scores=distances,
            metadata=np.array(json.dumps({"identity": identity})),
        )
    temporary.replace(destination)
    return time.perf_counter() - started


def cache_command(args):
    ort = importlib.import_module("onnxruntime")

    started = time.perf_counter()
    root, cache, model = (
        args.dataset_dir.resolve(),
        args.cache_dir.resolve(),
        args.model.resolve(strict=True),
    )
    samples, counts, exclusions, annotation_files = training_data(root)
    names = sorted(samples)
    if args.limit is not None:
        random.Random(args.seed).shuffle(names)
        names = sorted(names[: args.limit])
    records = [video_record(samples[name].video_file, counts[name]) for name in names]
    hard = sum(len(samples[name].ground_truth.hard_cuts) for name in names)
    print(
        f"Train: {len(names)}/{len(samples)} videos, {hard} hard cuts; exclusions: {exclusions}",
        flush=True,
    )
    if not hard:
        print("This selection has no hard cuts; it cannot establish recall/F1.")

    cv2.setNumThreads(1)
    ort.preload_dlls(cuda=True, cudnn=True, msvc=os.name == "nt", directory="")
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.cpu_threads, 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    weights_hash = sha256(model)
    session = ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=[
            (
                "CUDAExecutionProvider",
                {
                    "device_id": args.device_id,
                    "use_tf32": int(args.tf32),
                    "do_copy_in_default_stream": True,
                },
            ),
            "CPUExecutionProvider",
        ],
    )
    providers = session.get_provider_options()
    cuda = providers.get("CUDAExecutionProvider", {})
    if cuda.get("device_id") != str(args.device_id) or cuda.get("use_tf32") != str(int(args.tf32)):
        raise RuntimeError("CUDA initialization or requested device/TF32 settings failed.")
    session.disable_fallback()
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        len(inputs) != 1
        or len(outputs) != 1
        or inputs[0].type != "tensor(float)"
        or outputs[0].type != "tensor(float)"
        or len(inputs[0].shape) != 4
        or isinstance(inputs[0].shape[0], int)
    ):
        raise ValueError("Expected a dynamic-batch float32 NCHW/token ONNX export.")
    if sha256(model) != weights_hash:
        raise ValueError("Model changed while loading.")
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,uuid", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        inventory = None
    # Inventory contains all physical GPUs; device-id is CUDA's logical ordinal.
    context = {
        "format": 1,
        "runtime": "onnxruntime-cuda",
        "model_sha256": weights_hash,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "provider_options": providers,
        "batch_size": args.batch_size,
        "cpu_threads": args.cpu_threads,
        "preprocess_workers": args.workers,
        "sources": {
            module.__name__: sha256(Path(inspect.getfile(module)))
            for module in (models, embedding, video_backend, dataset)
        },
        "producer_sha256": sha256(Path(__file__)),
    }
    manifest = {
        "split": "train",
        "context": context,
        "dataset_dir": str(root),
        "model_path": str(model),
        "annotation_files": annotation_files,
        "available_videos": len(samples),
        "videos": records,
        "exclusions": exclusions,
        "selection": {"limit": args.limit, "seed": args.seed},
        "environment": {
            "python": sys.version,
            "gpu_inventory": inventory,
            "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        },
    }
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(old[key] != manifest[key] for key in ("split", "context", "annotation_files")):
            raise ValueError("Cache recipe changed. Use a separate cache directory.")
    missing = set()
    for record in records:
        path = cache / f"{record['name']}.npz"
        if path.exists():
            load_cache(path, {"context": context, "video": record})
        else:
            missing.add(record["name"])
    run_path = cache / f"run-{time.time_ns()}.json"
    run = {"manifest": manifest, "complete": False, "videos": []}
    write_json(run_path, run)
    write_json(manifest_path, manifest)
    if missing:
        infer_batch(session, np.zeros((args.batch_size, 3, 224, 224), dtype=np.float32))
    new_frames, seconds = 0, 0.0
    for index, record in enumerate(records, 1):
        name = record["name"]
        if name in missing:
            elapsed = cache_video(
                samples[name].video_file,
                cache / f"{name}.npz",
                {"context": context, "video": record},
                session,
                args.batch_size,
                args.workers,
            )
            new_frames += record["frames"]
            seconds += elapsed
            print(
                f"[{index}/{len(records)}] {name}: {record['frames'] / elapsed:.2f} cache FPS",
                flush=True,
            )
            run["videos"].append({"video": name, "seconds": elapsed})
        else:
            print(f"[{index}/{len(records)}] reused: {name}", flush=True)
            run["videos"].append({"video": name, "reused": True})
        write_json(run_path, run)
    run.update(
        complete=True,
        command_seconds=time.perf_counter() - started,
        new_frames=new_frames,
        new_video_seconds=seconds,
        cache_fps=new_frames / seconds if seconds else None,
    )
    write_json(run_path, run)
    print(f"Run record: {run_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch_size, args.workers, args.cpu_threads) < 1 or args.device_id < 0:
        parser.error("Use positive batch/thread counts and a nonnegative device ID.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    cache_command(args)


if __name__ == "__main__":
    main()
