from huggingface_hub import snapshot_download
import os

dataset_dir = r"C:\Users\mingu\.datasets\asset-harvester-checkpoints"
os.makedirs(dataset_dir, exist_ok=True)

print(f"Downloading models to {dataset_dir}...")
snapshot_download(repo_id="nvidia/asset-harvester", local_dir=dataset_dir, local_dir_use_symlinks=False)
print("Download complete!")
