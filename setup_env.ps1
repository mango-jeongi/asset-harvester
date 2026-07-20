$ErrorActionPreference = "Stop"

$VENV_DIR = "C:\Users\mingu\.venvs\asset-harvester"
$DATASET_DIR = "C:\Users\mingu\.datasets\asset-harvester-checkpoints"
$ENV:VIRTUAL_ENV = $VENV_DIR

Write-Host "Creating dataset directory..."
if (-not (Test-Path -Path $DATASET_DIR)) {
    New-Item -ItemType Directory -Path $DATASET_DIR | Out-Null
}

Write-Host "Installing huggingface_hub..."
uv pip install --python $VENV_DIR huggingface_hub[cli]

Write-Host "Downloading models..."
# Run hf from the venv
uv run --python $VENV_DIR huggingface-cli download nvidia/asset-harvester --local-dir $DATASET_DIR

Write-Host "Installing gsplat (this may take a while)..."
uv pip install --python $VENV_DIR --no-cache-dir --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@b60e917c95afc449c5be33a634f1f457e116ff5e"

Write-Host "Installing asset-harvester..."
uv pip install --python $VENV_DIR --extra-index-url https://download.pytorch.org/whl/cu128 -e ".[ncore-parser,multiview_diffusion,tokengs,camera-estimator]"

Write-Host "Setup complete!"
