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

"""Render 16 orbit views per drone CAD model for synthetic data generation.

Designed to run headless inside Blender:

    blender --background --python scripts/data_generation/render_drone_views.py -- \\
        --input_dir data_samples/synthetic_drones/raw_cad \\
        --output_dir data_samples/synthetic_drones/renders

When Blender is unavailable, ``--fallback_pillow`` generates placeholder views
for pipeline smoke tests (no photorealistic geometry).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    import bpy  # type: ignore
    import mathutils  # type: ignore

    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False
    mathutils = None  # type: ignore[assignment]

DEFAULT_NUM_VIEWS = 16
DEFAULT_RESOLUTION = 512
DEFAULT_CAM_DIST = 2.5
SUPPORTED_EXTENSIONS = {".gltf", ".glb", ".obj", ".fbx", ".blend"}


def fibonacci_sphere(num_views: int, offset: float = 0.0) -> np.ndarray:
    """Return unit camera position directions on a Fibonacci sphere."""
    if num_views == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    indices = np.arange(num_views, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    y = 1.0 - (indices / (num_views - 1)) * 2.0
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden_angle * indices + offset
    x = np.cos(theta) * radius
    z = np.sin(theta) * radius
    return np.stack([x, y, z], axis=1)


def horizontal_fov_degrees(sensor_width: float, focal_length: float) -> float:
  return math.degrees(2.0 * math.atan(sensor_width / (2.0 * focal_length)))


def build_camera_json(
    frame_filenames: list[str],
    mask_filenames: list[str],
    cam_dirs: np.ndarray,
    cam_dist: float,
    fovs: list[float],
    object_lwh: list[float],
) -> dict:
    return {
        "frame_filenames": frame_filenames,
        "mask_filenames": mask_filenames,
        "normalized_cam_positions": cam_dirs.tolist(),
        "cam_dists": [float(cam_dist)] * len(frame_filenames),
        "cam_fovs": [float(v) for v in fovs],
        "object_lwh": object_lwh,
    }


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def _import_model(model_path: Path) -> None:
    suffix = model_path.suffix.lower()
    if suffix in {".gltf", ".glb"}:
        bpy.ops.import_scene.gltf(filepath=str(model_path))
    elif suffix == ".obj":
        bpy.ops.import_scene.obj(filepath=str(model_path))
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(model_path))
    elif suffix == ".blend":
        with bpy.data.libraries.load(str(model_path), link=False) as (data_from, data_to):
            data_to.objects = data_from.objects
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    else:
        raise ValueError(f"Unsupported model format: {model_path}")


def _normalize_object() -> tuple[list[float], float]:
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects found after import")

    bpy.context.view_layer.update()
    min_corner = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
    max_corner = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)
    for obj in meshes:
        for corner in obj.bound_box:
            world = obj.matrix_world @ mathutils.Vector(corner)
            corner_np = np.array(world[:3], dtype=np.float64)
            min_corner = np.minimum(min_corner, corner_np)
            max_corner = np.maximum(max_corner, corner_np)

    center = (min_corner + max_corner) / 2.0
    extent = max_corner - min_corner
    max_extent = float(np.max(extent))
    if max_extent <= 0:
        max_extent = 1.0

    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.location -= mathutils.Vector(center.tolist())
            obj.scale = [s / max_extent for s in obj.scale]

    bpy.context.view_layer.update()
    lwh = (extent / max_extent).tolist()
    return lwh, max_extent


def _setup_render(resolution: int, motion_blur: bool) -> tuple[float, float]:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = 64
    scene.cycles.use_motion_blur = motion_blur
    if motion_blur:
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = 0.35

    cam_data = bpy.data.cameras.new("RenderCamera")
    cam_obj = bpy.data.objects.new("RenderCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    return cam_data.sensor_width, cam_data.lens


def _setup_lighting(randomize: bool) -> None:
    if randomize:
        energy = np.random.uniform(800.0, 2500.0)
        angle = np.random.uniform(0.2, 1.0)
    else:
        energy = 1500.0
        angle = 0.5

    light_data = bpy.data.lights.new(name="KeyLight", type="AREA")
    light_data.energy = energy
    light_data.size = 2.0
    light_obj = bpy.data.objects.new(name="KeyLight", object_data=light_data)
    bpy.context.collection.objects.link(light_obj)
    light_obj.location = (3.0, -3.0, 4.0)
    light_obj.rotation_euler = (angle, 0.0, 0.8)


def _look_at(cam_obj, target: tuple[float, float, float]) -> None:
    direction = mathutils.Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_model_blender(
    model_path: Path,
    output_dir: Path,
    num_views: int,
    resolution: int,
    cam_dist: float,
    motion_blur: bool,
    randomize_lighting: bool,
    seed: int,
) -> None:
    np.random.seed(seed)
    _clear_scene()
    _import_model(model_path)
    object_lwh, _ = _normalize_object()
    sensor_width, focal_length = _setup_render(resolution, motion_blur)
    _setup_lighting(randomize_lighting)

    input_views_dir = output_dir / "input_views"
    input_views_dir.mkdir(parents=True, exist_ok=True)

    cam_dirs = fibonacci_sphere(num_views, offset=np.random.uniform(0.0, 2.0 * np.pi))
    fov = horizontal_fov_degrees(sensor_width, focal_length)

    frame_filenames: list[str] = []
    mask_filenames: list[str] = []
    fovs: list[float] = []

    scene = bpy.context.scene
    cam_obj = scene.camera
    assert cam_obj is not None

    for idx, direction in enumerate(cam_dirs):
        cam_obj.location = tuple((direction * cam_dist).tolist())
        _look_at(cam_obj, (0.0, 0.0, 0.0))

        frame_name = f"frame_{idx:02d}.jpeg"
        mask_name = f"mask_{idx:02d}.png"
        rgba_path = input_views_dir / f"_tmp_{idx:02d}.png"
        scene.render.filepath = str(rgba_path)
        bpy.ops.render.render(write_still=True)

        from PIL import Image

        rgba = Image.open(rgba_path).convert("RGBA")
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba, mask=rgba.split()[-1])
        rgb.save(input_views_dir / frame_name, "JPEG", quality=95)

        alpha = np.array(rgba.split()[-1])
        mask = Image.fromarray(alpha)
        mask.save(input_views_dir / mask_name)

        rgba_path.unlink(missing_ok=True)
        frame_filenames.append(frame_name)
        mask_filenames.append(mask_name)
        fovs.append(fov)

    camera_json = build_camera_json(frame_filenames, mask_filenames, cam_dirs, cam_dist, fovs, object_lwh)
    with open(input_views_dir / "camera.json", "w") as f:
        json.dump(camera_json, f, indent=2)

    metadata = {
        "source_model": str(model_path.resolve()),
        "num_views": num_views,
        "resolution": resolution,
        "renderer": "blender",
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def render_model_fallback(
    model_path: Path,
    output_dir: Path,
    num_views: int,
    resolution: int,
    cam_dist: float,
    seed: int,
) -> None:
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    input_views_dir = output_dir / "input_views"
    input_views_dir.mkdir(parents=True, exist_ok=True)

    cam_dirs = fibonacci_sphere(num_views, offset=float(rng.uniform(0.0, 2.0 * np.pi)))
    fov = 45.0
    object_lwh = [1.0, 1.0, 1.0]

    frame_filenames: list[str] = []
    mask_filenames: list[str] = []
    fovs: list[float] = []

    for idx, _direction in enumerate(cam_dirs):
        frame_name = f"frame_{idx:02d}.jpeg"
        mask_name = f"mask_{idx:02d}.png"

        img = Image.new("RGB", (resolution, resolution), (240, 240, 245))
        draw = ImageDraw.Draw(img)
        margin = resolution // 6
        draw.ellipse((margin, margin, resolution - margin, resolution - margin), fill=(80, 80, 90))
        draw.text((margin, margin // 2), model_path.stem[:24], fill=(30, 30, 30))
        img.save(input_views_dir / frame_name, "JPEG", quality=95)

        mask = Image.new("L", (resolution, resolution), 0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.ellipse((margin, margin, resolution - margin, resolution - margin), fill=255)
        mask.save(input_views_dir / mask_name)

        frame_filenames.append(frame_name)
        mask_filenames.append(mask_name)
        fovs.append(fov)

    camera_json = build_camera_json(frame_filenames, mask_filenames, cam_dirs, cam_dist, fovs, object_lwh)
    with open(input_views_dir / "camera.json", "w") as f:
        json.dump(camera_json, f, indent=2)

    metadata = {
        "source_model": str(model_path.resolve()),
        "num_views": num_views,
        "resolution": resolution,
        "renderer": "pillow_fallback",
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def discover_models(input_dir: Path) -> list[Path]:
    models: list[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            models.append(path)
    return models


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render multiview drone SDG samples")
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory of raw CAD models")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for rendered sample folders")
    parser.add_argument("--num_views", type=int, default=DEFAULT_NUM_VIEWS)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--cam_dist", type=float, default=DEFAULT_CAM_DIST)
    parser.add_argument("--limit", type=int, default=0, help="Max models to render (0 = all)")
    parser.add_argument("--motion_blur", action="store_true", help="Enable Blender motion blur")
    parser.add_argument("--no_randomize_lighting", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fallback_pillow",
        action="store_true",
        help="Generate placeholder views without Blender (for smoke tests)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if IN_BLENDER:
        argv = argv if argv is not None else sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parse_args(argv)

    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    models = discover_models(args.input_dir)
    if args.limit > 0:
        models = models[: args.limit]
    if not models:
        raise SystemExit(f"No supported models found under {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    use_blender = IN_BLENDER and not args.fallback_pillow

    for index, model_path in enumerate(models):
        sample_name = f"drone_{index + 1:04d}"
        sample_dir = args.output_dir / sample_name
        sample_dir.mkdir(parents=True, exist_ok=True)
        print(f"Rendering {model_path.name} -> {sample_dir}")
        if use_blender:
            render_model_blender(
                model_path=model_path,
                output_dir=sample_dir,
                num_views=args.num_views,
                resolution=args.resolution,
                cam_dist=args.cam_dist,
                motion_blur=args.motion_blur,
                randomize_lighting=not args.no_randomize_lighting,
                seed=args.seed + index,
            )
        else:
            render_model_fallback(
                model_path=model_path,
                output_dir=sample_dir,
                num_views=args.num_views,
                resolution=args.resolution,
                cam_dist=args.cam_dist,
                seed=args.seed + index,
            )

    print(f"Rendered {len(models)} models to {args.output_dir}")


if __name__ == "__main__":
    main()
