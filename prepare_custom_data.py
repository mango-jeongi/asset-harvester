import os
import glob
from PIL import Image, ImageOps

DATASET_ROOT = r"C:\Users\mingu\.datasets\UAV_dataset_EO_IR-nbsXw2\Dataset_Mendeley_data\Labelled_UAV_Images\Labelled EO_IR Dataset\UAV_eo_Dataset"
OUTPUT_DIR = r"data_samples\custom_drones"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Find DJI Mavic 2 images (start with 01, 02, 03) in the train set
image_files = glob.glob(os.path.join(DATASET_ROOT, "images", "train", "01*.png"))
image_files = sorted(image_files)[:5]

for img_path in image_files:
    basename = os.path.basename(img_path)
    txt_name = basename.replace(".png", ".txt")
    txt_path = os.path.join(DATASET_ROOT, "labels", "train", txt_name)
    
    if not os.path.exists(txt_path):
        print(f"Label not found for {basename}")
        continue
        
    with open(txt_path, "r") as f:
        # Format: class x_center y_center width height (normalized)
        lines = f.readlines()
        if not lines:
            continue
        parts = lines[0].strip().split()
        x_c, y_c, w, h = map(float, parts[1:])
        
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    
    # Convert to pixels
    cx, cy = x_c * W, y_c * H
    box_w, box_h = w * W, h * H
    
    # 1.5x padding
    box_w *= 1.5
    box_h *= 1.5
    
    # Make it a square
    side = max(box_w, box_h)
    
    left = int(cx - side / 2)
    top = int(cy - side / 2)
    right = int(cx + side / 2)
    bottom = int(cy + side / 2)
    
    # Crop and handle out-of-bounds by padding with 0 (black)
    cropped = img.crop((left, top, right, bottom))
    
    # Resize to 512x512
    resized = cropped.resize((512, 512), Image.Resampling.LANCZOS)
    
    sample_id = basename.split(".")[0]
    sample_dir = os.path.join(OUTPUT_DIR, sample_id)
    os.makedirs(sample_dir, exist_ok=True)
    
    out_path = os.path.join(sample_dir, "frame.jpeg")
    resized.save(out_path, "JPEG")
    print(f"Processed {basename} -> {out_path}")

print("\nDone cropping! Now we need to run the segmentation model.")
