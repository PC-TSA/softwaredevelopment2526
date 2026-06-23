import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2

class RetinalOCTDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images.astype("float32") / 255.0

        self.masks = masks.astype("int64")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = cv2.resize(self.images[idx], (224, 224))

        mask = cv2.resize(
            self.masks[idx],
            (224, 224),
            interpolation=cv2.INTER_NEAREST
        )

        img = torch.tensor(img).unsqueeze(0)

        mask = torch.tensor(mask)

        return img, mask

def dice_loss(pred, target, smooth=1):
    pred = torch.softmax(pred, dim=1)

    target = F.one_hot(
        target.long(),
        num_classes=8
    ).permute(0, 3, 1, 2).float()

    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))

    dice = (2.0 * intersection + smooth) / (union + smooth)

    return 1 - dice.mean()

from model import SwinUnet

images = np.load("resized_images.npy")
labels = np.load("resized_labeledimages.npy")

split = int(0.8 * len(images))
train_dataset = RetinalOCTDataset(images[:split], labels[:split])
val_dataset = RetinalOCTDataset(images[split:], labels[split:])

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SwinUnet(
    img_size=(224, 224),
    in_chans=1,
    num_classes=8
).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 20

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for img, mask in tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{num_epochs}"
    ):
        img, mask = img.to(device), mask.to(device)

        pred = model(img)

        loss = dice_loss(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(
        f"Epoch {epoch + 1}: "
        f"Train Loss = {train_loss / len(train_loader):.4f}"
    )

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for img, mask in val_loader:
            img, mask = img.to(device), mask.to(device)
            pred = model(img)
            loss = dice_loss(pred, mask)
            val_loss += loss.item()

    print(
        f"Epoch {epoch + 1}: "
        f"Val Loss = {val_loss / len(val_loader):.4f}"
    )

torch.save(model.state_dict(), "swin_unet_retinal.pth")