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

"""Tests for the synthetic drone dataset preparation pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PREPARE_SCRIPT = _REPO_ROOT / "scripts" / "training" / "prepare_drone_dataset.py"
_PROTOTYPE_ROOT = _REPO_ROOT / "data_samples" / "synthetic_drones" / "_pytest_prototype"


def _run_prepare(*args: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(_PREPARE_SCRIPT), *args]
    return subprocess.run(cmd, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def prototype_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_drones")
    renders_dir = root / "renders"
    dataset_dir = root / "dataset"

    result = _run_prepare(
        "--renders_dir",
        str(renders_dir),
        "--dataset_dir",
        str(dataset_dir),
        "--create_prototype",
        "3",
    )
    assert result.returncode == 0, result.stderr

    split_result = _run_prepare(
        "--renders_dir",
        str(renders_dir),
        "--dataset_dir",
        str(dataset_dir),
    )
    assert split_result.returncode == 0, split_result.stderr
    return dataset_dir


def test_prepare_script_creates_train_val_split(prototype_dataset: Path):
    train_dir = prototype_dataset / "train"
    val_dir = prototype_dataset / "val"
    assert train_dir.is_dir()
    assert val_dir.is_dir()

    train_samples = [p for p in train_dir.iterdir() if p.is_dir()]
    val_samples = [p for p in val_dir.iterdir() if p.is_dir()]
    assert len(train_samples) + len(val_samples) == 3
    assert len(train_samples) >= 2
    assert len(val_samples) >= 1

    summary_path = prototype_dataset / "dataset_summary.json"
    assert summary_path.is_file()
    with open(summary_path) as f:
        summary = json.load(f)
    assert summary["train_count"] == len(train_samples)
    assert summary["val_count"] == len(val_samples)


def test_verify_passes_on_prepared_dataset(prototype_dataset: Path):
    result = _run_prepare("--verify", "--dataset_dir", str(prototype_dataset / "train"))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Verification passed" in result.stdout


def test_verify_detects_missing_camera_json(tmp_path: Path):
    bad_sample = tmp_path / "drone_bad"
    input_views = bad_sample / "input_views"
    input_views.mkdir(parents=True)
    (input_views / "frame_00.jpeg").write_bytes(b"not-a-real-jpeg")

    from scripts.training.prepare_drone_dataset import verify_sample_dir

    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    errors = verify_sample_dir(bad_sample)
    assert any("camera.json" in err for err in errors)


@pytest.mark.skipif(not os.path.isdir(_REPO_ROOT / "data_samples" / "rectified_AV_objects"), reason="no samples")
def test_existing_rectified_samples_pass_verify():
    data_root = _REPO_ROOT / "data_samples" / "rectified_AV_objects"
    result = _run_prepare("--verify", "--dataset_dir", str(data_root), "--resolution", "512")
    assert result.returncode == 0, result.stdout + result.stderr
