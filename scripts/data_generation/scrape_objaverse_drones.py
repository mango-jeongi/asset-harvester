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

"""Download UAV-related 3D models from Objaverse (and optional local CAD folders).

Usage:
    python scripts/data_generation/scrape_objaverse_drones.py --limit 50
    python scripts/data_generation/scrape_objaverse_drones.py --custom_dir /path/to/cad_models
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

DEFAULT_OUTPUT = Path("data_samples/synthetic_drones/raw_cad")
DEFAULT_TAGS = (
    "drone",
    "quadcopter",
    "hexacopter",
    "fixed-wing",
    "fixed wing",
    "uav",
    "aircraft",
    "loitering",
    "munition",
)


def _normalize_tag(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _matches_uav_tag(text: str, tags: tuple[str, ...]) -> bool:
    normalized = _normalize_tag(text)
    return any(tag in normalized for tag in tags)


def _collect_objaverse_uids(tags: tuple[str, ...]) -> list[str]:
    try:
        import objaverse
    except ImportError as exc:
        raise SystemExit(
            "The objaverse package is required for Objaverse downloads. "
            "Install with: pip install objaverse"
        ) from exc

    annotations = objaverse.load_annotations()
    matched: list[str] = []
    for uid, meta in annotations.items():
        searchable = " ".join(
            str(meta.get(key, ""))
            for key in ("name", "description", "tags", "categories", "category")
        )
        if _matches_uav_tag(searchable, tags):
            matched.append(uid)
    return sorted(set(matched))


def _download_objaverse_models(uids: list[str], output_dir: Path) -> list[Path]:
    import objaverse

    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = objaverse.load_objects(uids=uids, download_dir=str(output_dir))
    paths: list[Path] = []
    for uid, model_path in downloaded.items():
        src = Path(model_path)
        if not src.exists():
            continue
        dest = output_dir / uid
        if src.resolve() != dest.resolve():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(src), str(dest))
        paths.append(dest)
    return paths


def _ingest_custom_models(custom_dir: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    extensions = {".gltf", ".glb", ".obj", ".fbx", ".blend"}
    ingested: list[Path] = []
    for src in sorted(custom_dir.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in extensions:
            continue
        dest = output_dir / f"custom_{src.stem}{src.suffix.lower()}"
        if not dest.exists():
            shutil.copy2(src, dest)
        ingested.append(dest)
    return ingested


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Objaverse and/or local CAD for UAV models")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for downloaded .gltf / .obj assets",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of Objaverse models to download (0 = no Objaverse download)",
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        default=list(DEFAULT_TAGS),
        help="Substring tags used to filter Objaverse annotations",
    )
    parser.add_argument(
        "--custom_dir",
        type=Path,
        default=None,
        help="Optional local folder of .gltf / .fbx / .obj CAD models to copy into output_dir",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to write a JSON manifest of downloaded assets",
    )
    args = parser.parse_args()

    tags = tuple(_normalize_tag(t) for t in args.tags)
    downloaded_paths: list[Path] = []

    if args.custom_dir is not None:
        if not args.custom_dir.is_dir():
            raise SystemExit(f"--custom_dir does not exist: {args.custom_dir}")
        custom_paths = _ingest_custom_models(args.custom_dir, args.output_dir)
        downloaded_paths.extend(custom_paths)
        print(f"Ingested {len(custom_paths)} custom CAD models from {args.custom_dir}")

    if args.limit > 0:
        uids = _collect_objaverse_uids(tags)
        if not uids:
            print("No Objaverse models matched the UAV tag filters.")
        else:
            selected = uids[: args.limit]
            print(f"Matched {len(uids)} Objaverse models; downloading {len(selected)}")
            objaverse_paths = _download_objaverse_models(selected, args.output_dir)
            downloaded_paths.extend(objaverse_paths)
            print(f"Downloaded {len(objaverse_paths)} Objaverse models to {args.output_dir}")

    if not downloaded_paths:
        raise SystemExit("No models downloaded. Provide --custom_dir and/or --limit > 0 with objaverse installed.")

    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    manifest = {
        "count": len(downloaded_paths),
        "assets": [str(p.resolve()) for p in downloaded_paths],
        "tags": list(tags),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest with {len(downloaded_paths)} assets to {manifest_path}")


if __name__ == "__main__":
    main()
