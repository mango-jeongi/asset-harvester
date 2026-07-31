# AGENTS.md

## Cursor Cloud specific instructions

### Branching workflow

`agent/overnight-run` is the integration branch for agent work. All Cursor-generated
branches (`cursor/...`) must **branch off `agent/overnight-run`** and **merge back into
`agent/overnight-run`** when done — do not target `main` for day-to-day work. Open a PR
to `main` only once the app is fully working. When creating PRs for `cursor/...`
branches, set the base branch to `agent/overnight-run`.

### What this repo is

Asset Harvester is an **NVIDIA GPU/CUDA batch ML pipeline** (image-to-3D Gaussian
splat assets for AV simulation). It is a single Python package (`asset_harvester/`)
plus `benchmark/` and post-training workflows. There are **no web services, HTTP
ports, or databases** — everything is CLI / file I/O. See `README.md` and
`docs/end_to_end_example.md` for the canonical workflows and commands.

### Cloud VM is CPU-only — what runs here and what does not

The cloud VM has **no NVIDIA GPU, no CUDA, and no conda**. The repo's canonical
`setup.sh` (conda + CUDA 12.8 toolkit + source-built `gsplat`) **cannot run here**
and should not be used in the cloud VM.

Instead this environment uses a **CPU-only virtualenv at `.venv/`** (created by the
startup update script) that supports the parts of the codebase that do not need a
GPU:

- **Lint/format/headers** (full repo) — see `CONTRIBUTING.MD` for the exact commands
  (`ruff check ...`, `ruff format --check ...`, `python scripts/check_license_headers.py`).
- **CPU test suite** — `python -m pytest tests/` (33 pass, 2 GPU tests auto-skip).

Activate the env first: `source .venv/bin/activate` (or call `.venv/bin/python` /
`.venv/bin/pytest` / `.venv/bin/ruff` directly).

**Cannot run in the cloud VM (needs a GPU host + conda + downloaded HF checkpoints):**
`run_inference.py` (multiview diffusion + Gaussian lifting), the TokenGS lifting,
`benchmark/eval.py` rendering, GPU training, and the `tests/.../test_training_gpu.py`
tests. Doing so requires an NVIDIA GPU (~16 GB VRAM), `bash setup.sh`, and
`hf download nvidia/asset-harvester --local-dir checkpoints`.

### Non-obvious gotchas

- `torch`/`torchvision` in `.venv` are **CPU wheels** (from `download.pytorch.org/whl/cpu`),
  not the CUDA 12.8 wheels `setup.sh` installs. `pyproject.toml` pins `torch==2.10.0`.
- `xformers` (fast cross-attention) and `gsplat` (Gaussian lifting) are **GPU-only and
  intentionally NOT installed** in the CPU env. `xformers` is imported lazily inside the
  cross-attention fast path, so the `SparseViewDiT` model still imports and can run a
  forward pass on CPU **only** via the manual-SDPA processor
  (`SparseViewDiTCrossAttnProcessor(use_manual_sdpa=True)`); self-attention already uses
  the manual path.
- The package is installed with `pip install -e . --no-deps` (deps are installed
  explicitly, skipping the GPU-only `xformers`/`nvidia-ncore`), so editable code changes
  are picked up without reinstalling.
- The venv needs the `python3.12-venv` system package (installed in the VM snapshot; the
  update script does not install system packages).
