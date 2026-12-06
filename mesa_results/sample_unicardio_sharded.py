"""Generate and merge the MESA UniCardio test set across available GPUs."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


REPO = Path("/root/personal_ppg2ecg")
SAMPLE_SCRIPT = REPO / "baseline/UniCardio/ppg2ecg/sample.py"
TRAIN_PROCESS = re.compile(r"^/venv/ppg/bin/python -u .*/baseline/UniCardio/ppg2ecg/train.py ")
PSPFLOW_PROCESS = re.compile(
    r"^/venv/ppg/bin/python -u v4/(train|evaluate_external)\.py "
)


def process_is_running(pattern):
    result = subprocess.run(
        ["ps", "-eo", "args="], check=True, capture_output=True, text=True
    )
    return any(pattern.search(line) for line in result.stdout.splitlines())


def make_shards(indices, shard_count):
    return [part for part in np.array_split(indices, shard_count) if len(part)]


def run_sampling(args, indices):
    args.shards_root.mkdir(parents=True, exist_ok=True)
    if process_is_running(TRAIN_PROCESS):
        raise RuntimeError("UniCardio training is still running")

    run_folder = args.shards_root / time.strftime("run_%Y%m%dT%H%M%SZ", time.gmtime())
    run_folder.mkdir()
    gpu_ids = [0, 2, 3] if process_is_running(PSPFLOW_PROCESS) else [0, 1, 2, 3]
    shards = make_shards(indices, len(gpu_ids))
    processes = []

    for shard_number, (gpu_id, shard_indices) in enumerate(zip(gpu_ids, shards)):
        shard_seed = args.seed + 1_000_003 * shard_number
        shard_folder = run_folder / f"part_{shard_number:02d}"
        shard_folder.mkdir(parents=True, exist_ok=True)
        index_path = shard_folder / "indices.npy"
        np.save(index_path, shard_indices)
        log_path = shard_folder / "sample.log"
        command = [
            sys.executable,
            "-u",
            str(SAMPLE_SCRIPT),
            "--data_dir",
            str(args.data_dir),
            "--ckpt",
            str(args.checkpoint),
            "--out_dir",
            str(shard_folder),
            "--indices",
            str(index_path),
            "--batch_size",
            str(args.batch_size),
            "--sample_steps",
            str(args.sample_steps),
            "--ddim",
            "1",
            "--n_samples",
            "1",
            "--num_workers",
            str(args.workers),
            "--seed",
            str(shard_seed),
        ]
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        environment["OMP_NUM_THREADS"] = "6"
        log_file = log_path.open("w")
        process = subprocess.Popen(
            command,
            cwd=REPO,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        processes.append((shard_number, process, log_file, len(shard_indices)))
        print(
            f"Started shard {shard_number} with {len(shard_indices)} rows on GPU {gpu_id}",
            flush=True,
        )

    remaining = {process.pid for _, process, _, _ in processes}
    while remaining:
        for shard_number, process, _, row_count in processes:
            if process.pid not in remaining:
                continue
            return_code = process.poll()
            if return_code is not None:
                remaining.remove(process.pid)
                print(
                    f"Shard {shard_number} exited with {return_code} "
                    f"after processing {row_count} planned rows",
                    flush=True,
                )
        if remaining:
            time.sleep(60)

    failed = []
    for shard_number, process, log_file, _ in processes:
        log_file.close()
        if process.returncode != 0:
            failed.append((shard_number, process.returncode))
    if failed:
        raise RuntimeError(f"UniCardio sampling shards failed: {failed}")
    return run_folder


def merge_shards(args, indices, run_folder):
    count = len(indices)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    shape = (count, 1250, 1)
    arrays = {
        name: np.lib.format.open_memmap(
            output / f"overall_{name}_data.npy",
            mode="w+",
            dtype=np.float32,
            shape=shape,
        )
        for name in ("fake", "gt", "gt_ppg")
    }
    coverage = np.zeros(count, dtype=np.uint8)
    shard_metadata = []

    for shard_folder in sorted(run_folder.glob("part_*")):
        shard_indices = np.load(shard_folder / "subset_indices.npy")
        if np.any(shard_indices < 0) or np.any(shard_indices >= count):
            raise ValueError(f"Invalid row index in {shard_folder}")
        if np.any(coverage[shard_indices]):
            raise ValueError(f"Duplicate output rows in {shard_folder}")
        for name in arrays:
            shard = np.load(
                shard_folder / f"overall_{name}_data.npy", mmap_mode="r"
            )
            if shard.shape != (len(shard_indices), 1250, 1):
                raise ValueError(f"Unexpected {name} shape in {shard_folder}: {shard.shape}")
            arrays[name][shard_indices] = shard
        coverage[shard_indices] = 1
        shard_metadata.append(
            {
                "folder": str(shard_folder),
                "rows": len(shard_indices),
                "seed": json.loads((shard_folder / "generation.json").read_text())["seed"],
                "sample_log": str(shard_folder / "sample.log"),
            }
        )

    if not np.all(coverage):
        missing = int(np.count_nonzero(coverage == 0))
        raise RuntimeError(f"UniCardio merged output is missing {missing} rows")
    for array in arrays.values():
        array.flush()
    np.save(output / "target_indices.npy", indices)

    reference_dir = REPO / "mesa_results/cardioflow_100k_test"
    for name, reference_name in (("gt", "gt"), ("gt_ppg", "gt_ppg")):
        reference = np.load(
            reference_dir / f"overall_{reference_name}_data.npy", mmap_mode="r"
        )
        if not np.array_equal(arrays[name], reference):
            raise ValueError(f"Merged UniCardio {name} rows differ from the shared test targets")

    first_part = sorted(run_folder.glob("part_*"))[0]
    source_metadata = json.loads((first_part / "generation.json").read_text())
    metadata = {
        **source_metadata,
        "target_indices": str(output / "target_indices.npy"),
        "test_count": count,
        "sampling_rate": 125,
        "sample_length": 1250,
        "ddim": True,
        "sampling_steps": args.sample_steps,
        "n_samples": 1,
        "seed": args.seed,
        "seed_strategy": "base seed plus 1000003 times shard number",
        "batch_size": args.batch_size,
        "shards_root": str(run_folder),
        "shards": shard_metadata,
    }
    (output / "generation.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"merged_rows": count, "shards": shard_metadata}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sample-steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reference_indices = np.load(
        REPO / "mesa_results/cardioflow_100k_test/target_indices.npy"
    )
    expected = np.arange(len(reference_indices), dtype=np.int64)
    if not np.array_equal(reference_indices, expected):
        raise ValueError("Reference baseline rows are not in complete test order")

    run_folder = run_sampling(args, reference_indices)
    merge_shards(args, reference_indices, run_folder)


if __name__ == "__main__":
    main()
