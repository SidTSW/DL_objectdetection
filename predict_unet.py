import torch
import numpy as np
import rasterio
import segmentation_models_pytorch as smp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATCH_SIZE = 256

# -----------------------------
# Load Image
# -----------------------------
image_path = "data/raw/Sentinel2_Chandigarh.tif"

with rasterio.open(image_path) as src:
    image = src.read().astype(np.float32)
    meta = src.meta

image = image / 10000.0

h, w = image.shape[1], image.shape[2]
prediction_full = np.zeros((h, w), dtype=np.uint8)

# -----------------------------
# Load Model
# -----------------------------
model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=image.shape[0],
    classes=4
)

model.load_state_dict(torch.load("models/unet_model.pth", map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# -----------------------------
# Patch-wise Prediction
# -----------------------------
with torch.no_grad():
    for i in range(0, h - PATCH_SIZE, PATCH_SIZE):
        for j in range(0, w - PATCH_SIZE, PATCH_SIZE):

            img_patch = image[:, i:i+PATCH_SIZE, j:j+PATCH_SIZE]
            img_tensor = torch.tensor(img_patch).unsqueeze(0).to(DEVICE)

            output = model(img_tensor)
            pred_patch = torch.argmax(output, dim=1).squeeze().cpu().numpy()

            prediction_full[i:i+PATCH_SIZE, j:j+PATCH_SIZE] = pred_patch

# -----------------------------
# Save Raster
# -----------------------------
meta.update({
    "count": 1,
    "dtype": "uint8"
})

with rasterio.open("outputs/prediction_unet.tif", "w", **meta) as dst:
    dst.write(prediction_full, 1)

print("Improved prediction saved.")