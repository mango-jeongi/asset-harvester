$PYTHON_EXE = "C:\Users\mingu\.venvs\asset-harvester\Scripts\python.exe"

$IMAGE_ROOT = "data_samples\fused_root"
$CHECKPOINT_MV = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_multiview_diffusion.safetensors"
$CHECKPOINT_GS = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_tokengs_lifting.safetensors"
$CHECKPOINT_CAM = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_camera_estimator.safetensors"
$OUTPUT_DIR = "outputs\harvesting_fused"

Write-Host "Running Asset Harvester Inference Pipeline on ALL 4 drone images simultaneously..."
& $PYTHON_EXE run_inference.py `
    --diffusion_checkpoint $CHECKPOINT_MV `
    --ahc_checkpoint $CHECKPOINT_CAM `
    --image_dir $IMAGE_ROOT `
    --output_dir $OUTPUT_DIR `
    --lifting_checkpoint $CHECKPOINT_GS `
    --offload_model_to_cpu `
    --max_samples 1

Write-Host "Inference complete! Pseudo-SfM merged results are in the outputs\harvesting_fused directory."
