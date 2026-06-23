import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import time

class SpeckleNoise(object):
    def __init__(self, std=0.1):
        self.std = std

    def __call__(self, img_tensor):
        noise = torch.randn_like(img_tensor) * self.std
        return torch.clamp(img_tensor + img_tensor * noise, 0.0, 1.0)

class SpeckleMap(object):
    def __init__(self, kernel_size=5):
        self.kernel_size = kernel_size

        self.registered_kernel = torch.ones((1, 1, kernel_size, kernel_size)) / (kernel_size ** 2)

    def __call__(self, img_tensor):
        pad = self.kernel_size // 2

        blurred = F.conv2d(
            img_tensor.unsqueeze(0),
            self.registered_kernel,
            padding=pad
        ).squeeze(0)

        speckle_residual = img_tensor - blurred

        return torch.cat((img_tensor, speckle_residual), dim=0)

class TransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_hidden_dim, use_gating=True):
        super().__init__()
        self.use_gating = use_gating

        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, embed_dim)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        if use_gating:
            self.gate_fc = nn.Linear(embed_dim, 1)

    def forward(self, x):
        y = self.norm1(x)

        if self.use_gating:
            gate = torch.sigmoid(self.gate_fc(y))
            gate = gate.clone()
            gate[:, 0, :] = 1.0
            y = y * gate

        x = x + self.attn(y, y, y)[0]

        x = x + self.mlp(self.norm2(x))
        return x

class SpeckleAwareViT(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=16,
        in_chans=2,
        num_classes=4,
        embed_dim=256,
        depth=8,
        num_heads=8
    ):
        super().__init__()

        self.patch_embed = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        num_patches = (image_size // patch_size) ** 2

        self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.pos_drop = nn.Dropout(0.1)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, embed_dim * 4)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)

        class_tokens = self.class_token.expand(x.size(0), -1, -1)
        x = torch.cat((class_tokens, x), dim=1)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        cls = self.norm(x)[:, 0]
        return self.fc(cls)

def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots()
    cax = ax.matshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(cax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

def plot_roc_curve(y_true, y_scores, n_classes):
    y_true_bin = np.eye(n_classes)[y_true]

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"Class {i} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        SpeckleNoise(0.1),
        SpeckleMap(),

        transforms.Normalize([0.5, 0.0], [0.5, 0.5]),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        SpeckleMap(),
        transforms.Normalize([0.5, 0.0], [0.5, 0.5]),
    ])

    train_loader = DataLoader(
        datasets.ImageFolder("OCT2017/train", transform=train_transform),
        batch_size=32,
        shuffle=True,
    )
    val_loader = DataLoader(
        datasets.ImageFolder("OCT2017/val", transform=test_transform),
        batch_size=32,
        shuffle=False,
    )
    test_loader = DataLoader(
        datasets.ImageFolder("OCT2017/test", transform=test_transform),
        batch_size=32,
        shuffle=False,
    )

    model = SpeckleAwareViT().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(10):
        model.train()
        start_time = time.time()

        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/10")

        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=float(loss.item()))

        epoch_time = time.time() - start_time
        epoch_loss = total_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                val_loss += criterion(outputs, labels).item() * images.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()

        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        print(
            f"Epoch {epoch + 1}/10 - Time: {epoch_time:.2f}s, "
            f"Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
        )

    model.eval()
    y_true, y_pred, y_scores = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(outputs.argmax(1).cpu().numpy())
            y_scores.extend(F.softmax(outputs, dim=1).cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    print("Test Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred))

    class_names = ["CNV", "DME", "DRUSEN", "NORMAL"]
    plot_confusion_matrix(confusion_matrix(y_true, y_pred), class_names)
    plot_roc_curve(y_true, y_scores, n_classes=4)

if __name__ == "__main__":
    main()