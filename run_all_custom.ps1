$PYTHON_EXE = "C:\Users\mingu\.venvs\asset-harvester\Scripts\python.exe"

$IMAGE_ROOT = "data_samples\custom_drones"
$CHECKPOINT_MV = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_multiview_diffusion.safetensors"
$CHECKPOINT_GS = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_tokengs_lifting.safetensors"
$CHECKPOINT_CAM = "C:\Users\mingu\.datasets\asset-harvester-checkpoints\AH_camera_estimator.safetensors"
$OUTPUT_DIR = "outputs\harvesting_custom"

# Find all the custom drone subfolders we prepared
$droneFolders = Get-ChildItem -Path $IMAGE_ROOT -Directory

foreach ($folder in $droneFolders) {
    Write-Host "`n========================================================"
    Write-Host "Processing Drone: $($folder.Name)"
    Write-Host "========================================================"
    
    # We pass the specific subfolder directly as the image_dir
    $TARGET_DIR = Join-Path $IMAGE_ROOT $folder.Name
    
    & $PYTHON_EXE run_inference.py `
        --diffusion_checkpoint $CHECKPOINT_MV `
        --ahc_checkpoint $CHECKPOINT_CAM `
        --image_dir $TARGET_DIR `
        --output_dir $OUTPUT_DIR `
        --lifting_checkpoint $CHECKPOINT_GS `
        --offload_model_to_cpu `
        --max_samples 1
        
    Write-Host "Finished processing $($folder.Name)!"
    Write-Host "Python process exited. RAM is fully flushed for the next image."
    Start-Sleep -Seconds 5
}

Write-Host "`nAll custom drones have been fully processed!"
