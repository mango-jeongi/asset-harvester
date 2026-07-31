# PowerShell inference script for drone SFT: merge LoRA weights and run full pipeline.
#
# Usage:
#   .\run_fused_drone_sft_inference.ps1
#
# Override paths via environment variables before invocation.

$PYTHON_EXE = if ($env:PYTHON_EXE) { $env:PYTHON_EXE } else { "python" }

$IMAGE_ROOT = if ($env:IMAGE_ROOT) { $env:IMAGE_ROOT } else { "data_samples\custom_drones\01001" }
$BASE_CHECKPOINT = if ($env:BASE_CHECKPOINT) { $env:BASE_CHECKPOINT } else { "checkpoints\AH_multiview_diffusion.safetensors" }
$LORA_DIR = if ($env:LORA_DIR) { $env:LORA_DIR } else { "outputs\drone_sft_lora" }
$LORA_ADAPTER = if ($env:LORA_ADAPTER) { $env:LORA_ADAPTER } else { Join-Path $LORA_DIR "transformer_lora" }
$MERGED_CHECKPOINT = if ($env:MERGED_CHECKPOINT) { $env:MERGED_CHECKPOINT } else { "outputs\drone_sft_lora\merged_transformer" }
$CHECKPOINT_GS = if ($env:CHECKPOINT_GS) { $env:CHECKPOINT_GS } else { "checkpoints\AH_tokengs_lifting.safetensors" }
$CHECKPOINT_CAM = if ($env:CHECKPOINT_CAM) { $env:CHECKPOINT_CAM } else { "checkpoints\AH_camera_estimator.safetensors" }
$OUTPUT_DIR = if ($env:OUTPUT_DIR) { $env:OUTPUT_DIR } else { "outputs\drone_sft_inference" }

Write-Host "Merging LoRA adapter from $LORA_ADAPTER into base checkpoint..."
& $PYTHON_EXE -m asset_harvester.multiview_diffusion.training.merge_lora `
    --base_checkpoint $BASE_CHECKPOINT `
    --lora_dir $LORA_ADAPTER `
    --output_dir $MERGED_CHECKPOINT

Write-Host "Running Asset Harvester inference on drone crops in $IMAGE_ROOT ..."
& $PYTHON_EXE run_inference.py `
    --diffusion_checkpoint $MERGED_CHECKPOINT `
    --ahc_checkpoint $CHECKPOINT_CAM `
    --image_dir $IMAGE_ROOT `
    --output_dir $OUTPUT_DIR `
    --lifting_checkpoint $CHECKPOINT_GS `
    --offload_model_to_cpu `
    --max_samples 1

Write-Host "Inference complete. Inspect gaussians.ply under $OUTPUT_DIR"
