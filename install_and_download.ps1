$ErrorActionPreference = "Stop"
$VENV_DIR = "C:\Users\mingu\.venvs\asset-harvester"
$PYTHON_EXE = "$VENV_DIR\Scripts\python.exe"

Write-Host "Installing huggingface_hub explicitly into the venv..."
uv pip install --python $VENV_DIR huggingface_hub

Write-Host "Installing gsplat with --no-build-isolation (this may take a while)..."
uv pip install --python $VENV_DIR --no-cache-dir --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@b60e917c95afc449c5be33a634f1f457e116ff5e"

Write-Host "Downloading huggingface models..."
& $PYTHON_EXE download_models.py

Write-Host "Installation and Download Complete!"
