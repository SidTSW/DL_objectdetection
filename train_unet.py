import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import rasterio
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

PATCH_SIZE = 256
EPOCHS = 15
BATCH_SIZE = 4

# -----------------------------
# Patch Dataset
# -----------------------------
class PatchDataset(Dataset):
    def __init__(self, image_path, label_path):
        with rasterio.open(image_path) as src:
            image = src.read().astype(np.float32)
        with rasterio.open(label_path) as src:
            label = src.read(1).astype(np.int64)

        image = image / 10000.0

        self.patches = []

        h, w = label.shape

        for i in range(0, h - PATCH_SIZE, PATCH_SIZE):
            for j in range(0, w - PATCH_SIZE, PATCH_SIZE):

                img_patch = image[:, i:i+PATCH_SIZE, j:j+PATCH_SIZE]
                lbl_patch = label[i:i+PATCH_SIZE, j:j+PATCH_SIZE]

                # Skip patches that are completely empty
                if np.unique(lbl_patch).size > 1:
                    self.patches.append((img_patch, lbl_patch))

        print("Total patches:", len(self.patches))

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        img, lbl = self.patches[idx]
        return torch.tensor(img), torch.tensor(lbl)


# -----------------------------
# Load Dataset
# -----------------------------
dataset = PatchDataset(
    "data/raw/Sentinel2_Chandigarh.tif",
    "data/labels/Training_Labels.tif"
)

loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# -----------------------------
# Model
# -----------------------------
model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=dataset.patches[0][0].shape[0],
    classes=4
).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for imgs, lbls in loader:
        imgs = imgs.to(DEVICE)
        lbls = lbls.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "models/unet_model.pth")
print("Improved model saved.")