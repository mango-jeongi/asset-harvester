#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare synthetic drone renders for SparseViewDiT post-training.

Converts render output folders into the ncore-parser sample layout expected by
``asset_harvester.multiview_diffusion.training.dataset`` and performs a 90/10
train/validation split.

Usage:
    python scripts/training/prepare_drone_dataset.py \\
        --renders_dir data_samples/synthetic_drones/renders \\
        --dataset_dir data_samples/synthetic_drones/dataset

    python scripts/training/prepare_drone_dataset.py --verify \\
        --dataset_dir data_samples/synthetic_drones/dataset/train
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image

DEFAULT_RENDERS_DIR = Path("data_samples/synthetic_drones/renders")
DEFAULT_DATASET_DIR = Path("data_samples/synthetic_drones/dataset")
EXPECTED_RESOLUTION = 512
REQUIRED_CAMERA_KEYS = (
    "frame_filenames",
    "mask_filenames",
    "normalized_cam_positions",
    "cam_dists",
    "cam_fovs",
    "object_lwh",
)


def discover_render_samples(renders_dir: Path) -> list[Path]:
    samples: list[Path] = []
    for child in sorted(renders_dir.iterdir()):
        if child.is_dir() and (child / "input_views" / "camera.json").is_file():
            samples.append(child)
    return samples


def copy_sample(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def split_samples(samples: list[Path], val_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    if not samples:
        return [], []
    shuffled = list(samples)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, []
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_samples = shuffled[:val_count]
    train_samples = shuffled[val_count:]
    return train_samples, val_samples


def write_sample_paths(dataset_dir: Path, split_name: str, sample_names: list[str]) -> None:
    split_dir = dataset_dir / split_name
    manifest = {"samples": sample_names}
    with open(split_dir / "sample_paths.json", "w") as f:
        json.dump(manifest, f, indent=2)


def prepare_dataset(
    renders_dir: Path,
    dataset_dir: Path,
    val_ratio: float,
    seed: int,
) -> tuple[int, int]:
    samples = discover_render_samples(renders_dir)
    if not samples:
        raise SystemExit(f"No render samples with input_views/camera.json found in {renders_dir}")

    train_samples, val_samples = split_samples(samples, val_ratio=val_ratio, seed=seed)
    train_root = dataset_dir / "train"
    val_root = dataset_dir / "val"
    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)

    train_names: list[str] = []
    for src in train_samples:
        name = src.name
        copy_sample(src, train_root / name)
        train_names.append(name)

    val_names: list[str] = []
    for src in val_samples:
        name = src.name
        copy_sample(src, val_root / name)
        val_names.append(name)

    write_sample_paths(dataset_dir, "train", train_names)
    write_sample_paths(dataset_dir, "val", val_names)

    summary = {
        "renders_dir": str(renders_dir.resolve()),
        "dataset_dir": str(dataset_dir.resolve()),
        "train_count": len(train_names),
        "val_count": len(val_names),
        "val_ratio": val_ratio,
        "seed": seed,
    }
    with open(dataset_dir / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return len(train_names), len(val_names)


def verify_sample_dir(sample_dir: Path, expected_resolution: int = EXPECTED_RESOLUTION) -> list[str]:
    errors: list[str] = []
    input_views = sample_dir / "input_views"
    camera_path = input_views / "camera.json"
    if not camera_path.is_file():
        return [f"{sample_dir}: missing input_views/camera.json"]

    try:
        with open(camera_path) as f:
            cam_data = json.load(f)
    except json.JSONDecodeError as exc:
        return [f"{sample_dir}: invalid camera.json ({exc})"]

    for key in REQUIRED_CAMERA_KEYS:
        if key not in cam_data:
            errors.append(f"{sample_dir}: camera.json missing key '{key}'")

    frame_names = cam_data.get("frame_filenames", [])
    mask_names = cam_data.get("mask_filenames", [])
    if not frame_names:
        errors.append(f"{sample_dir}: camera.json has no frame_filenames")
    if len(frame_names) != len(mask_names):
        errors.append(f"{sample_dir}: frame/mask filename count mismatch")

    for frame_name, mask_name in zip(frame_names, mask_names):
        frame_path = input_views / frame_name
        mask_path = input_views / mask_name
        if not frame_path.is_file():
            errors.append(f"{sample_dir}: missing frame {frame_name}")
            continue
        if not mask_path.is_file():
            errors.append(f"{sample_dir}: missing mask {mask_name}")
            continue

        with Image.open(frame_path) as frame_img:
            if frame_img.size != (expected_resolution, expected_resolution):
                errors.append(
                    f"{sample_dir}: {frame_name} has size {frame_img.size}, expected "
                    f"({expected_resolution}, {expected_resolution})"
                )

        with Image.open(mask_path) as mask_img:
            mask = mask_img.convert("L")
            if mask.getbbox() is None:
                errors.append(f"{sample_dir}: mask {mask_name} is empty")

    poses = cam_data.get("normalized_cam_positions", [])
    if len(poses) != len(frame_names):
        errors.append(f"{sample_dir}: normalized_cam_positions length mismatch")

    return errors


def verify_dataset_root(data_root: Path, expected_resolution: int = EXPECTED_RESOLUTION) -> list[str]:
    from asset_harvester.multiview_diffusion.data.sample_loading import discover_sample_dirs

    sample_dirs = discover_sample_dirs(str(data_root))
    if not sample_dirs:
        return [f"No sample directories found under {data_root}"]

    errors: list[str] = []
    for sample_dir in sample_dirs:
        errors.extend(verify_sample_dir(Path(sample_dir), expected_resolution=expected_resolution))
    return errors


def create_prototype_samples(output_dir: Path, count: int = 5, num_views: int = 16) -> None:
    """Create minimal valid samples for local smoke tests without Blender."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from scripts.data_generation.render_drone_views import render_model_fallback

    raw_dir = output_dir / "_prototype_models"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        model_path = raw_dir / f"prototype_{idx + 1:02d}.obj"
        if not model_path.exists():
            model_path.write_text("# prototype placeholder\n")

    renders_dir = output_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        model_path = raw_dir / f"prototype_{idx + 1:02d}.obj"
        sample_dir = renders_dir / f"drone_{idx + 1:04d}"
        render_model_fallback(
            model_path=model_path,
            output_dir=sample_dir,
            num_views=num_views,
            resolution=EXPECTED_RESOLUTION,
            cam_dist=2.5,
            seed=idx,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare synthetic drone dataset for post-training")
    parser.add_argument("--renders_dir", type=Path, default=DEFAULT_RENDERS_DIR)
    parser.add_argument("--dataset_dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Validate camera.json, 512x512 frames, and non-empty masks under --dataset_dir",
    )
    parser.add_argument(
        "--create_prototype",
        type=int,
        default=0,
        metavar="N",
        help="Generate N placeholder render samples for smoke testing",
    )
    parser.add_argument("--resolution", type=int, default=EXPECTED_RESOLUTION, help="Expected frame size for --verify")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.create_prototype > 0:
        create_prototype_samples(args.renders_dir.parent, count=args.create_prototype)
        print(f"Created {args.create_prototype} prototype render samples under {args.renders_dir.parent / 'renders'}")

    if args.verify:
        errors = verify_dataset_root(args.dataset_dir, expected_resolution=args.resolution)
        if errors:
            print("Verification failed:")
            for err in errors:
                print(f"  - {err}")
            raise SystemExit(1)
        print(f"Verification passed for {args.dataset_dir}")
        return

    train_count, val_count = prepare_dataset(
        renders_dir=args.renders_dir,
        dataset_dir=args.dataset_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Prepared dataset at {args.dataset_dir}: {train_count} train / {val_count} val samples")


if __name__ == "__main__":
    main()
