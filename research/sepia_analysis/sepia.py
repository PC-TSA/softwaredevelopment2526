import os
import csv
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torchvision.models import swin_t, Swin_T_Weights
from sklearn.metrics import classification_report, accuracy_score
from scipy.ndimage import gaussian_filter, uniform_filter
from skimage import feature, morphology

classes = ["CNV", "DME", "DRUSEN", "NORMAL"]
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
data_dir = "OCT-2017/test"
csv_out = "sadvt_results.csv"
model_path = "sadvt_best_seed42.pt"
mean, std = 0.38, 0.21

class LearnableGating(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.fc(x)

class RobustSpeckleMap:
    def __init__(self):
        self.low_sigma, self.high_sigma = 1.0, 5.0

        self.norm_win, self.percentile = 15, 85

        self.min_abs_thresh, self.edge_sigma = 0.2, 2
        self.edge_disk_radius = 4

        self.gate = LearnableGating().eval()

    def __call__(self, img):
        img = img.convert("L").resize((224, 224))
        arr = np.array(img).astype(np.float32) / 255.0

        bandpass = gaussian_filter(arr, self.low_sigma) - gaussian_filter(arr, self.high_sigma)

        local_mean = uniform_filter(bandpass, self.norm_win)
        local_std = np.sqrt(uniform_filter((bandpass - local_mean) ** 2, self.norm_win))
        denom = np.where(local_std < 1e-6, 1e-6, local_std)
        normed = (bandpass - local_mean) / denom

        speckle_mask = (normed > np.percentile(normed, self.percentile)) & (normed > self.min_abs_thresh)

        edge = morphology.dilation(
            feature.canny(arr, self.edge_sigma),
            morphology.disk(self.edge_disk_radius)
        )
        speckle_map = speckle_mask * (~edge)

        percent = np.count_nonzero(speckle_map) / speckle_map.size

        w = self.gate(torch.tensor([[percent]], dtype=torch.float32)).detach().numpy()[0]

        blended = w[0] * arr + w[1] * speckle_map.astype(np.float32)

        return torch.from_numpy(blended).unsqueeze(0).float()

class SpeckleAwareSwin(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = swin_t(weights=Swin_T_Weights.DEFAULT)

        self.backbone.features[0][0] = nn.Conv2d(1, 96, 4, 4)

        self.backbone.head = nn.Identity()

        self.head = nn.Linear(768, 4)

    def forward(self, x):
        feat = self.backbone(x)
        logits = self.head(feat)
        return logits, feat

model = SpeckleAwareSwin().to(device)

model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model.eval()

speckle = RobustSpeckleMap()
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    speckle,
    transforms.Normalize([mean], [std])
])

features_by_class = {c: [] for c in classes}
records = []

print("[INFO] Running predictions...")
for cls in classes:
    folder = os.path.join(data_dir, cls)
    for fname in tqdm(os.listdir(folder), desc=f"Processing {cls}"):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            continue

        path = os.path.join(folder, fname)
        try:
            img = transform(Image.open(path)).unsqueeze(0).to(device)

            with torch.no_grad():
                logits, feat = model(img)

            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

            pred = classes[np.argmax(probs)]

            feat_np = feat.squeeze().cpu().numpy()
            features_by_class[pred].append(feat_np)

            records.append([fname, pred, feat_np, cls] + list(probs))
        except:
            continue

centers = {
    cls: np.mean(features_by_class[cls], axis=0) if features_by_class[cls] else np.zeros(768)
    for cls in classes
}

def assign_severity(cls, feat):
    if cls == "NORMAL":
        return "normal"

    d = np.linalg.norm(feat - centers[cls])

    dists = [np.linalg.norm(f - centers[cls]) for f in features_by_class[cls]]

    q1, q2, q3 = np.percentile(dists, [25, 50, 75])

    if d < q1:
        return "early"
    elif d < q2:
        return "mild-low"
    elif d < q3:
        return "mild-high"
    else:
        return "severe"

with open(csv_out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Image Name",
        "Predicted Class",
        "Predicted Severity",
        "Actual Class",
        "Confidence CNV",
        "Confidence DME",
        "Confidence DRUSEN",
        "Confidence NORMAL"
    ])

    for r in records:
        fname, pred_class, feat, actual_class = r[:4]
        probs = r[4:]

        severity = assign_severity(pred_class, feat)

        writer.writerow([fname, pred_class, severity, actual_class] +
                        [f"{p:.4f}" for p in probs])

y_true = [r[3] for r in records]
y_pred = [r[1] for r in records]

print("\nAccuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=classes))
print(f"\nCSV saved at: {csv_out}")