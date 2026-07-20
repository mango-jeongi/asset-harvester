$ErrorActionPreference = "Stop"
$VENV_DIR = "C:\Users\mingu\.venvs\asset-harvester"

Write-Host "Installing setuptools..."
uv pip install --python $VENV_DIR setuptools

Write-Host "Installing gsplat with --no-build-isolation..."
uv pip install --python $VENV_DIR --no-cache-dir --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@b60e917c95afc449c5be33a634f1f457e116ff5e"

Write-Host "Downloading huggingface models..."
uv run --python $VENV_DIR python download_models.py

Write-Host "Fix Setup Complete!"
