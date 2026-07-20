$PYTHON_EXE = "C:\Users\mingu\.venvs\asset-harvester\Scripts\python.exe"

$DATA_ROOT = "data_samples\rectified_AV_objects\"
$CHECKPOINT_MV = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_multiview_diffusion.safetensors"
$CHECKPOINT_GS = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_tokengs_lifting.safetensors"
$OUTPUT_DIR = "outputs\harvesting"

Write-Host "Running Asset Harvester Inference Pipeline on sample data..."
& $PYTHON_EXE run_inference.py `
    --diffusion_checkpoint $CHECKPOINT_MV `
    --data_root $DATA_ROOT `
    --output_dir $OUTPUT_DIR `
    --lifting_checkpoint $CHECKPOINT_GS `
    --offload_model_to_cpu `
    --max_samples 1

Write-Host "Inference complete! Results are in the outputs\harvesting directory."
