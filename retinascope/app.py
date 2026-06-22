"""
RetinaScope — Flask backend
Adds: file upload + filename matching to preset images for t-SNE/report linkage.
"""

import io, json, base64, hashlib, uuid, csv, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from flask import Flask, jsonify, send_file, abort, render_template, request

try:
    from . import gpt5_report
    GPT5_MODULE_AVAILABLE = True
except ImportError:
    GPT5_MODULE_AVAILABLE = False
    print('⚠ gpt5_report module not found — clinical reports disabled')

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    from PIL import Image
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from scipy.ndimage import gaussian_filter, uniform_filter
    from skimage import feature, morphology
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

BASE_DIR    = Path(__file__).parent
IMAGES_DIR  = BASE_DIR / "images"
TSNE_DIR    = BASE_DIR / "t-SNE"
GPT5_DIR    = BASE_DIR / "GPT-5"
MODELS_DIR  = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
GPT5_CACHE_DIR = GPT5_DIR / 'cache'
for d in (IMAGES_DIR, TSNE_DIR, GPT5_DIR, GPT5_CACHE_DIR, MODELS_DIR, UPLOADS_DIR):
    d.mkdir(exist_ok=True)

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
NUM_IMAGES  = 11

CURRENT_UPLOAD = {"path": None, "id": None, "matched_idx": None, "filename": None}


# ══ SA-DVT ════════════════════════════════════════════════════════════════════
if TORCH_AVAILABLE:
    class LearnableGating(nn.Module):
        def __init__(self, in_features=8):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_features, 32), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(32, 16), nn.ReLU(),
                nn.Linear(16, 2), nn.Softmax(dim=1),
            )

        def forward(self, oct_img, speckle):
            B = oct_img.shape[0]
            oct_flat   = oct_img.view(B, -1)
            oct_mean   = oct_flat.mean(dim=1, keepdim=True)
            oct_std    = oct_flat.std(dim=1, keepdim=True)
            oct_sorted = oct_flat.sort(dim=1).values
            N = oct_sorted.shape[1]
            oct_p25 = oct_sorted[:, int(0.25 * N)].unsqueeze(1)
            oct_p75 = oct_sorted[:, int(0.75 * N)].unsqueeze(1)
            sp_flat = speckle.view(B, -1)
            sp_density = sp_flat.mean(dim=1, keepdim=True)
            sp_std     = sp_flat.std(dim=1, keepdim=True)
            sp_sorted  = sp_flat.sort(dim=1).values
            sp_p25     = sp_sorted[:, int(0.25 * N)].unsqueeze(1)
            sp_p75     = sp_sorted[:, int(0.75 * N)].unsqueeze(1)
            sp_contrast = sp_p75 - sp_p25
            sp_active   = (sp_flat > 0).float()
            sp_active_mean = (oct_flat * sp_active).sum(dim=1, keepdim=True) / \
                             (sp_active.sum(dim=1, keepdim=True) + 1e-6)
            feat = torch.cat([oct_mean, oct_std, oct_p25, oct_p75,
                              sp_density, sp_std, sp_contrast, sp_active_mean], dim=1)
            return self.net(feat)

    class SpeckleAwareSwin(nn.Module):
        def __init__(self, num_classes=4, dropout=0.4):
            super().__init__()
            from torchvision.models import swin_t, Swin_T_Weights
            self.gate = LearnableGating(in_features=8)
            self.backbone = swin_t(weights=Swin_T_Weights.DEFAULT)
            self.backbone.features[0][0] = nn.Conv2d(1, 96, kernel_size=4, stride=4)
            self.backbone.head = nn.Identity()
            self.dropout = nn.Dropout(float(dropout))
            self.head = nn.Linear(768, num_classes)

        def forward(self, x):
            oct_img = x[:, 0:1]
            speckle = x[:, 1:2]
            weights = self.gate(oct_img, speckle)
            w_oct     = weights[:, 0].view(-1, 1, 1, 1)
            w_speckle = weights[:, 1].view(-1, 1, 1, 1)
            blended = w_oct * oct_img + w_speckle * speckle
            out = self.backbone(blended)
            out = self.dropout(out)
            return self.head(out)

        def extract_features(self, x):
            """Returns 768-d backbone output (penultimate features) for SEPIA."""
            oct_img = x[:, 0:1]
            speckle = x[:, 1:2]
            weights = self.gate(oct_img, speckle)
            w_oct = weights[:, 0].view(-1, 1, 1, 1)
            w_speckle = weights[:, 1].view(-1, 1, 1, 1)
            blended = w_oct * oct_img + w_speckle * speckle
            return self.backbone(blended)


# ══ Swin-UNet ═════════════════════════════════════════════════════════════════
if TORCH_AVAILABLE:
    class ConvBlock(nn.Module):
        def __init__(self, ic, oc):
            super().__init__()
            self.c = nn.Sequential(
                nn.Conv2d(ic, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(True),
                nn.Conv2d(oc, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(True))
        def forward(self, x): return self.c(x)

    class UpBlock(nn.Module):
        def __init__(self, ic, sc, oc):
            super().__init__()
            self.up = nn.ConvTranspose2d(ic, oc, 2, stride=2)
            self.conv = ConvBlock(oc + sc, oc)
        def forward(self, x, skip):
            x = self.up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class SwinUnet(nn.Module):
        def __init__(self, in_chans=1, num_classes=8):
            super().__init__()
            from timm.models.swin_transformer import swin_tiny_patch4_window7_224
            self.encoder = swin_tiny_patch4_window7_224(pretrained=False)
            self.encoder.patch_embed.proj = nn.Conv2d(in_chans, 96, kernel_size=4, stride=4)
            self.d4 = UpBlock(768, 384, 384)
            self.d3 = UpBlock(384, 192, 192)
            self.d2 = UpBlock(192,  96,  96)
            self.d1 = nn.Sequential(nn.ConvTranspose2d(96, 64, 2, stride=2), ConvBlock(64, 64))
            self.head = nn.Conv2d(64, num_classes, 1)

        def forward(self, x):
            x  = self.encoder.patch_embed(x)
            x1 = self.encoder.layers[0](x)
            x2 = self.encoder.layers[1](x1)
            x3 = self.encoder.layers[2](x2)
            x4 = self.encoder.layers[3](x3)
            x1, x2, x3, x4 = [t.permute(0, 3, 1, 2) for t in [x1, x2, x3, x4]]
            out = self.head(self.d1(self.d2(self.d3(self.d4(x4, x3), x2), x1)))
            return F.interpolate(out, size=(224, 224), mode="bilinear", align_corners=False)


# ══ SpeckleMapTransform ═══════════════════════════════════════════════════════
class SpeckleMapTransform:
    def __init__(self, low_sigma=1.0, high_sigma=5.0, norm_win=15,
                 percentile=85, min_abs_thresh=0.2, edge_sigma=2, edge_disk_radius=2):
        self.low_sigma = float(low_sigma); self.high_sigma = float(high_sigma)
        self.norm_win = int(norm_win); self.percentile = float(percentile)
        self.min_abs_thresh = float(min_abs_thresh)
        self.edge_sigma = float(edge_sigma); self.edge_disk_radius = int(edge_disk_radius)

    def __call__(self, img):
        img_pil = img.convert("L").resize((224, 224))
        img_np  = np.array(img_pil).astype(np.float32) / 255.0
        lowpass  = gaussian_filter(img_np, sigma=self.low_sigma)
        highpass = gaussian_filter(img_np, sigma=self.high_sigma)
        bandpass = lowpass - highpass
        local_mean = uniform_filter(bandpass, size=self.norm_win)
        local_sq   = uniform_filter((bandpass - local_mean) ** 2, size=self.norm_win)
        local_std  = np.sqrt(np.abs(local_sq))
        safe_std   = np.where(local_std < 1e-6, 1e-6, local_std)
        bandpass_norm = (bandpass - local_mean) / safe_std
        valid = bandpass_norm[~np.isnan(bandpass_norm)]
        dyn_thresh = np.percentile(valid, self.percentile)
        speckle_mask = (bandpass_norm > dyn_thresh) & (bandpass_norm > self.min_abs_thresh)
        edges = feature.canny(img_np, sigma=self.edge_sigma)
        thick_edges = morphology.dilation(edges, morphology.disk(self.edge_disk_radius))
        sp = speckle_mask.astype(np.float32) * (~thick_edges).astype(np.float32)
        oct_t = torch.from_numpy(img_np).unsqueeze(0).float()
        sp_t  = torch.from_numpy(sp).unsqueeze(0).float()
        return torch.cat([oct_t, sp_t], dim=0)


def build_clf_transform():
    if not (TORCH_AVAILABLE and SCIPY_AVAILABLE):
        return None
    normalize = T.Normalize(mean=[0.38, 0.0], std=[0.21, 1.0])
    speckle_t = SpeckleMapTransform()
    def transform(pil_img):
        return normalize(speckle_t(pil_img))
    return transform


# ══ Model loading ═════════════════════════════════════════════════════════════
classifier = None
segmenter = None
clf_transform = None

def load_models():
    global classifier, segmenter, clf_transform
    if not TORCH_AVAILABLE:
        print("⚠ PyTorch not available — demo mode")
        return
    clf_search = (sorted(MODELS_DIR.glob("sadvt_v3_60k_best_seed*.pt")) +
                  sorted(MODELS_DIR.glob("sadvt*.pt")) +
                  [MODELS_DIR / "classifier.pt"])
    for p in clf_search:
        if not p.exists(): continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            model = SpeckleAwareSwin(num_classes=4, dropout=0.4)
            state = ckpt.get("model_state", ckpt)
            model.load_state_dict(state); model.eval()
            classifier = model
            ep, acc = ckpt.get("epoch", "?"), ckpt.get("best_val_acc", "?")
            print(f"✓ SA-DVT loaded: {p.name}  (epoch={ep}, val_acc={acc})")
            break
        except Exception as e:
            print(f"⚠ SA-DVT load error ({p.name}): {e}")

    seg_search = ([MODELS_DIR / "swinunet_best.pt"] +
                  sorted(MODELS_DIR.glob("swinunet*.pt")) +
                  [MODELS_DIR / "segmenter.pt"])
    for p in seg_search:
        if not p.exists(): continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            model = SwinUnet(in_chans=1, num_classes=8)
            state = ckpt.get("model_state", ckpt)
            model.load_state_dict(state); model.eval()
            segmenter = model
            ep, dice = ckpt.get("epoch", "?"), ckpt.get("best_dice", "?")
            print(f"✓ Swin-UNet loaded: {p.name}  (epoch={ep}, best_dice={dice})")
            break
        except Exception as e:
            print(f"⚠ Swin-UNet load error ({p.name}): {e}")

    clf_transform = build_clf_transform()
    if clf_transform:
        print("✓ SpeckleMapTransform pipeline ready")

load_models()


# ══ helpers ═══════════════════════════════════════════════════════════════════
def image_path(idx):
    stem = f"image{idx:02d}"
    for ext in (".png", ".jpg", ".jpeg", ".tiff", ".tif"):
        p = IMAGES_DIR / (stem + ext)
        if p.exists():
            return p
    return None

def pil_open_idx(idx):
    p = image_path(idx)
    return Image.open(p).convert("RGB") if p else None

def pil_open_upload():
    p = CURRENT_UPLOAD["path"]
    if p is None or not p.exists(): return None
    return Image.open(p).convert("RGB")

def _demo_class(seed_idx):
    probs_raw = [int(hashlib.md5(f"cls{seed_idx}{c}".encode()).hexdigest(), 16) % 1000
                 for c in CLASS_NAMES]
    total = sum(probs_raw)
    probs = [round(p / total, 4) for p in probs_raw]
    return CLASS_NAMES[probs.index(max(probs))], probs

def predict_tta(model, x):
    p1 = F.softmax(model(x), dim=1)
    p2 = F.softmax(model(torch.flip(x, dims=[-1])), dim=1)
    return (p1 + p2) / 2.0


# ══ classification + segmentation (PIL-based) ═════════════════════════════════
def classify_pil(img, fallback_seed=0):
    if classifier is not None and clf_transform is not None and TORCH_AVAILABLE and img is not None:
        try:
            x = clf_transform(img).unsqueeze(0)
            with torch.no_grad():
                probs = predict_tta(classifier, x).squeeze()
            pl = [round(float(p), 4) for p in probs]
            return CLASS_NAMES[pl.index(max(pl))], pl
        except Exception as e:
            print(f"Classification error: {e}")
    return _demo_class(fallback_seed)

def gate_weights_pil(img):
    if classifier is None or clf_transform is None or not TORCH_AVAILABLE or img is None: return None
    try:
        x = clf_transform(img).unsqueeze(0)
        with torch.no_grad():
            gw = classifier.gate(x[:, 0:1], x[:, 1:2]).squeeze().tolist()
        return {"oct_weight": round(gw[0], 4), "speckle_weight": round(gw[1], 4)}
    except Exception:
        return None

SEG_LAYER_NAMES = ["Background", "RNFL", "GCL+IPL", "INL", "OPL", "ONL", "IS/OS", "RPE"]
SEG_COLORS_RGB = [(0,0,0),(140,0,212),(26,26,230),(0,230,230),(0,204,0),(255,242,0),(255,128,0),(230,13,13)]

def segment_pil(img, label="upload"):
    if segmenter is not None and TORCH_AVAILABLE and img is not None:
        try:
            if CV2_AVAILABLE:
                arr = np.array(img.convert("L"))
                img_224 = cv2.resize(arr, (224, 224)).astype(np.float32) / 255.0
            else:
                img_224 = np.array(img.convert("L").resize((224, 224))).astype(np.float32) / 255.0
            x = torch.tensor(img_224).unsqueeze(0).unsqueeze(0).float()
            with torch.no_grad():
                logits = segmenter(x)
            mask = logits.argmax(dim=1).squeeze().numpy().astype(np.uint8)
        except Exception as e:
            print(f"Segmentation error: {e}")
            mask = _demo_mask(label)
    else:
        mask = _demo_mask(label)

    overlay_b64 = _render_overlay(mask, img, label)
    mask_pil = Image.fromarray(mask, mode="L")
    buf = io.BytesIO()
    mask_pil.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode()
    return {"overlay_b64": overlay_b64, "mask_b64": mask_b64, "mask_size": 224}

def _demo_mask(seed_label):
    seed_int = sum(ord(c) for c in str(seed_label))
    rng = np.random.default_rng(seed=seed_int * 7 + 3)
    h, w = 224, 224
    mask = np.zeros((h, w), dtype=np.uint8)
    band = h // 9
    for i in range(1, 8):
        y0 = band + (i - 1) * (band // 2 + 6) + int(rng.integers(-6, 6))
        y1 = y0 + band // 2 + int(rng.integers(0, 14))
        mask[max(0, y0):min(h, y1), :] = i
    return mask

def _render_overlay(mask, img_pil, label):
    if not MPL_AVAILABLE: return ""
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    for i, rgb in enumerate(SEG_COLORS_RGB):
        if i == 0: continue
        overlay[mask == i] = [rgb[0]/255, rgb[1]/255, rgb[2]/255, 0.55]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=130)
    if img_pil:
        ax.imshow(img_pil.convert("L").resize((224, 224)), cmap="gray")
    else:
        ax.imshow(np.zeros((224, 224)), cmap="gray")
    ax.imshow(overlay, interpolation="nearest")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def load_tsne(idx):
    p = TSNE_DIR / f"tSNE{idx:02d}.png"
    if not p.exists(): return ""
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()

def load_report(idx):
    p = GPT5_DIR / f"report{idx:02d}.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None




# ══ SEPIA scoring (severity quantification) ═══════════════════════════════════
SEPIA_SCALE = [0.00, 62.60, 96.07, 101.31, 103.30, 106.00]
SEPIA_LABELS = ["NORMAL", "MILD", "MOD-I", "MOD-II", "SEVERE"]

normal_centroid    = None    # 768-d numpy array
class_breakpoints  = None    # {"CNV": {bp_raw, q1, q2, q3, n}, ...}

def load_sepia():
    global normal_centroid, class_breakpoints

    # NORMAL centroid (768-d)
    for p in [BASE_DIR / "normal_center.npy",
              MODELS_DIR / "normal_center.npy"]:
        if p.exists():
            try:
                normal_centroid = np.load(p)
                print(f"✓ SEPIA centroid loaded: {p.name}  shape={normal_centroid.shape}")
                break
            except Exception as e:
                print(f"⚠ SEPIA centroid load error: {e}")

    # Per-class breakpoints from SEPIA summary CSV
    for p in [BASE_DIR / "sadvt_sepia_summary.csv",
              BASE_DIR / "sepia_summary.csv"]:
        if not p.exists():
            continue
        try:
            from collections import defaultdict
            dists = defaultdict(list)
            with open(p) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    pc = row.get("pred_class", "")
                    if pc in ("CNV", "DME", "DRUSEN"):
                        try:
                            dists[pc].append(float(row["dist_to_normal"]))
                        except (KeyError, ValueError):
                            continue

            class_breakpoints = {}
            for cls in ("CNV", "DME", "DRUSEN"):
                if not dists[cls]:
                    continue
                arr = np.array(dists[cls])
                mn, mx = float(arr.min()), float(arr.max())
                q1, q2, q3 = [float(v) for v in np.percentile(arr, [25, 50, 75])]
                class_breakpoints[cls] = {
                    "bp_raw": [mn, q1, q2, q3, mx],
                    "q1": q1, "q2": q2, "q3": q3,
                    "n": int(len(arr)),
                }
                print(f"✓ SEPIA {cls}: n={len(arr)}  dist [{mn:.2f}-{mx:.2f}]  q [{q1:.2f}, {q2:.2f}, {q3:.2f}]")
            break
        except Exception as e:
            print(f"⚠ SEPIA CSV load error: {e}")

    if normal_centroid is None or class_breakpoints is None:
        print("⚠ SEPIA not configured (need normal_center.npy + sadvt_sepia_summary.csv in project root)")

load_sepia()


def piecewise_scale(dist, bp_raw, bp_pct):
    """Map raw distance to chart scale via piecewise linear interpolation."""
    dist = float(np.clip(dist, bp_raw[0], bp_raw[-1]))
    for i in range(len(bp_raw) - 1):
        lo_r, hi_r = bp_raw[i], bp_raw[i+1]
        lo_p, hi_p = bp_pct[i], bp_pct[i+1]
        if dist <= hi_r or i == len(bp_raw) - 2:
            if hi_r == lo_r:
                return lo_p
            t = (dist - lo_r) / (hi_r - lo_r)
            return float(lo_p + t * (hi_p - lo_p))
    return float(106.00)


def compute_sepia(img, pred_class):
    """Returns dict with severity, score, dist_to_normal — or None if not configured."""
    if normal_centroid is None or class_breakpoints is None or classifier is None or clf_transform is None:
        return None

    if pred_class == "NORMAL":
        return {
            "severity": "normal",
            "score": 0.0,
            "dist_to_normal": 0.0,
            "marker_pct": 10.0,         # middle of NORMAL zone
            "scale": SEPIA_SCALE,
            "labels": SEPIA_LABELS,
            "configured": True,
        }

    if pred_class not in class_breakpoints:
        return None

    try:
        x = clf_transform(img).unsqueeze(0)
        with torch.no_grad():
            emb = classifier.extract_features(x).squeeze().numpy()
        dist = float(np.linalg.norm(emb - normal_centroid))

        bp = class_breakpoints[pred_class]
        score = piecewise_scale(dist, bp["bp_raw"], SEPIA_SCALE[1:])

        q1, q2, q3 = bp["q1"], bp["q2"], bp["q3"]
        if   dist < q1: sev, zone_idx = "mild",        1
        elif dist < q2: sev, zone_idx = "moderate-I",  2
        elif dist < q3: sev, zone_idx = "moderate-II", 3
        else:           sev, zone_idx = "severe",      4

        # Marker position: 5 equal-width zones (NORMAL=zone 0, then 4 disease zones)
        # Within each zone, position by proportional score within that zone's range
        zone_start_pct = zone_idx * 20.0
        score_lo = SEPIA_SCALE[zone_idx]
        score_hi = SEPIA_SCALE[zone_idx + 1]
        within = (score - score_lo) / (score_hi - score_lo) if score_hi > score_lo else 0.5
        marker_pct = zone_start_pct + within * 20.0

        return {
            "severity":       sev,
            "score":          round(score, 2),
            "dist_to_normal": round(dist, 3),
            "marker_pct":     round(marker_pct, 2),
            "scale":          SEPIA_SCALE,
            "labels":         SEPIA_LABELS,
            "configured":     True,
            "class_n":        bp["n"],
            "class_dist_range": [round(bp["bp_raw"][0], 2), round(bp["bp_raw"][-1], 2)],
        }
    except Exception as e:
        print(f"SEPIA error: {e}")
        return None



def get_segmentation_pil(img_pil):
    """Render the colored segmentation overlay as a PIL image for GPT-5."""
    if not (segmenter is not None and TORCH_AVAILABLE and MPL_AVAILABLE and img_pil is not None):
        return None
    try:
        if CV2_AVAILABLE:
            arr     = np.array(img_pil.convert("L"))
            img_224 = cv2.resize(arr, (224, 224)).astype(np.float32) / 255.0
        else:
            img_224 = np.array(img_pil.convert("L").resize((224, 224))).astype(np.float32) / 255.0
        x = torch.tensor(img_224).unsqueeze(0).unsqueeze(0).float()
        with torch.no_grad():
            logits = segmenter(x)
        mask = logits.argmax(dim=1).squeeze().numpy().astype(np.uint8)

        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        for i, rgb in enumerate(SEG_COLORS_RGB):
            if i == 0: continue
            overlay[mask == i] = [rgb[0]/255, rgb[1]/255, rgb[2]/255, 0.55]
        fig, ax = plt.subplots(figsize=(6, 4), dpi=130)
        ax.imshow(img_pil.convert("L").resize((224, 224)), cmap="gray")
        ax.imshow(overlay, interpolation="nearest")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    except Exception as e:
        print(f"seg PIL error: {e}")
        return None


def generate_clinical_report(img_pil, force=False):
    """Top-level: classify -> segment -> GPT-5 -> cache. Returns dict."""
    if not GPT5_MODULE_AVAILABLE:
        return {"error": "GPT-5 module not loaded"}
    if img_pil is None:
        return {"error": "no image"}

    pred, _   = classify_pil(img_pil)
    seg_pil   = get_segmentation_pil(img_pil)
    return gpt5_report.generate_report(
        oct_pil=img_pil,
        seg_pil=seg_pil,
        disease_class=pred,
        cache_dir=GPT5_CACHE_DIR,
        force=force,
    )


# ══ Speckle-aware pipeline visualization ══════════════════════════════════════
def _arr_to_b64(arr, cmap="gray", signed=False):
    """Render a 2D float array as a base64 PNG using matplotlib."""
    if not MPL_AVAILABLE:
        return ""
    fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=90)
    if signed:
        vmax = np.abs(arr).max() + 1e-9
        ax.imshow(arr, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    else:
        ax.imshow(arr, cmap=cmap, interpolation="nearest")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def generate_pipeline_steps(img: Image.Image):
    """Run the SpeckleMapTransform step-by-step and return all intermediates."""
    if not (TORCH_AVAILABLE and SCIPY_AVAILABLE and MPL_AVAILABLE) or img is None:
        return {"steps": [], "error": "missing dependencies"}

    img_pil = img.convert("L").resize((224, 224))
    img_np  = np.array(img_pil).astype(np.float32) / 255.0

    steps = []

    # 1. Original
    steps.append({
        "name": "Grayscale OCT (224×224)",
        "description": "PIL → L → resize → normalize to [0,1]",
        "image": _arr_to_b64(img_np, cmap="gray"),
    })

    # 2. Low-pass blur
    lowpass = gaussian_filter(img_np, sigma=1.0)
    steps.append({
        "name": "Low-pass blur (σ=1.0)",
        "description": "Gaussian blur — preserves fine structure",
        "image": _arr_to_b64(lowpass, cmap="gray"),
    })

    # 3. High-pass blur
    highpass = gaussian_filter(img_np, sigma=5.0)
    steps.append({
        "name": "High-pass blur (σ=5.0)",
        "description": "Gaussian blur — captures coarse structure only",
        "image": _arr_to_b64(highpass, cmap="gray"),
    })

    # 4. DoG bandpass
    bandpass = lowpass - highpass
    steps.append({
        "name": "DoG band-pass",
        "description": "low − high — isolates mid-frequency speckle",
        "image": _arr_to_b64(bandpass, cmap="RdBu_r", signed=True),
    })

    # 5. Local Z-normalization
    local_mean = uniform_filter(bandpass, size=15)
    local_sq   = uniform_filter((bandpass - local_mean) ** 2, size=15)
    local_std  = np.sqrt(np.abs(local_sq))
    safe_std   = np.where(local_std < 1e-6, 1e-6, local_std)
    bp_norm    = (bandpass - local_mean) / safe_std
    steps.append({
        "name": "Local Z-normalization",
        "description": "Per-region (15×15 window) standardization",
        "image": _arr_to_b64(bp_norm, cmap="RdBu_r", signed=True),
    })

    # 6. Adaptive threshold mask
    valid          = bp_norm[~np.isnan(bp_norm)]
    dyn_thresh     = np.percentile(valid, 85)
    speckle_mask   = (bp_norm > dyn_thresh) & (bp_norm > 0.2)
    steps.append({
        "name": "Adaptive threshold mask",
        "description": "Top 15% percentile + abs threshold ≥ 0.2",
        "image": _arr_to_b64(speckle_mask.astype(np.float32), cmap="gray"),
    })

    # 7. Vessel detection (Canny + dilate)
    edges       = feature.canny(img_np, sigma=2)
    thick_edges = morphology.dilation(edges, morphology.disk(3))
    steps.append({
        "name": "Vessel mask (Canny + dilate)",
        "description": "Detect vessel walls — to exclude false speckle",
        "image": _arr_to_b64(thick_edges.astype(np.float32), cmap="hot"),
    })

    # 8. Final speckle map
    sp = speckle_mask.astype(np.float32) * (~thick_edges).astype(np.float32)
    steps.append({
        "name": "Final speckle map",
        "description": "Speckle mask × ¬vessels — fed to learnable gate",
        "image": _arr_to_b64(sp, cmap="gray"),
    })

    return {"steps": steps}


# ══ Flask app ═════════════════════════════════════════════════════════════════
app = Flask(__name__, template_folder="templates", static_folder="static")

@app.route("/")
def index(): return render_template("index.html")

@app.route("/dashboard")
def dashboard(): return render_template("dashboard.html")

@app.route("/api/images")
def api_images():
    return jsonify([
        {"index": i, "id": f"image{i:02d}", "available": image_path(i) is not None}
        for i in range(NUM_IMAGES)
    ])

@app.route("/api/image/<int:idx>")
def api_image(idx):
    p = image_path(idx)
    if p is None: abort(404)
    return send_file(p, mimetype="image/png")

@app.route("/api/classify/<int:idx>")
def api_classify(idx):
    img = pil_open_idx(idx)
    pred, probs = classify_pil(img, fallback_seed=idx)
    return jsonify({
        "image": f"image{idx:02d}",
        "predicted_class": pred,
        "probabilities": dict(zip(CLASS_NAMES, probs)),
        "gate_weights": gate_weights_pil(img),
        "tta_enabled": True,
        "model_loaded": classifier is not None,
    })

@app.route("/api/segment/<int:idx>")
def api_segment(idx):
    img = pil_open_idx(idx)
    result = segment_pil(img, label=f"image{idx:02d}")
    result.update({
        "image": f"image{idx:02d}",
        "layers": SEG_LAYER_NAMES,
        "layer_colors": SEG_COLORS_RGB,
        "model_loaded": segmenter is not None,
    })
    return jsonify(result)

@app.route("/api/tsne/<int:idx>")
def api_tsne(idx):
    return jsonify({"image": f"image{idx:02d}", "tsne_b64": load_tsne(idx)})

@app.route("/api/report/<int:idx>")
def api_report(idx):
    img = pil_open_idx(idx)
    if img is None:
        return jsonify({"error": f"image{idx:02d} not found"}), 404
    force = request.args.get("force", "0") == "1"
    report = generate_clinical_report(img, force=force)
    return jsonify(report)


# ── upload API ──────────────────────────────────────────────────────────────
ALLOWED_EXT = (".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp")

def _detect_match(filename):
    """If filename stem matches 'imageNN' pattern (NN in 00..10), return that index."""
    stem = Path(filename).stem.lower()
    for i in range(NUM_IMAGES):
        if stem == f"image{i:02d}":
            return i
    return None

@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "no file in request"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "empty filename"}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error": f"unsupported format: {ext}"}), 400

    if CURRENT_UPLOAD["path"] and CURRENT_UPLOAD["path"].exists():
        try: CURRENT_UPLOAD["path"].unlink()
        except Exception: pass

    upload_id = uuid.uuid4().hex[:8]
    save_path = UPLOADS_DIR / f"upload_{upload_id}{ext}"
    f.save(save_path)

    matched_idx = _detect_match(f.filename)

    CURRENT_UPLOAD["path"] = save_path
    CURRENT_UPLOAD["id"] = upload_id
    CURRENT_UPLOAD["matched_idx"] = matched_idx
    CURRENT_UPLOAD["filename"] = f.filename

    return jsonify({
        "success": True,
        "id": "upload",
        "filename": f.filename,
        "matched_idx": matched_idx,
    })

@app.route("/api/upload/image")
def api_upload_image():
    p = CURRENT_UPLOAD["path"]
    if p is None or not p.exists(): abort(404)
    return send_file(p)

@app.route("/api/upload/classify")
def api_upload_classify():
    img = pil_open_upload()
    if img is None: return jsonify({"error": "no upload"}), 404
    pred, probs = classify_pil(img, fallback_seed=99)
    return jsonify({
        "image": "upload",
        "predicted_class": pred,
        "probabilities": dict(zip(CLASS_NAMES, probs)),
        "gate_weights": gate_weights_pil(img),
        "tta_enabled": True,
        "model_loaded": classifier is not None,
        "matched_idx": CURRENT_UPLOAD["matched_idx"],
    })

@app.route("/api/upload/segment")
def api_upload_segment():
    img = pil_open_upload()
    if img is None: return jsonify({"error": "no upload"}), 404
    result = segment_pil(img, label="uploaded scan")
    result.update({
        "image": "upload",
        "layers": SEG_LAYER_NAMES,
        "layer_colors": SEG_COLORS_RGB,
        "model_loaded": segmenter is not None,
    })
    return jsonify(result)


@app.route("/api/pipeline/<int:idx>")
def api_pipeline(idx):
    img = pil_open_idx(idx)
    if img is None: return jsonify({"error": "image not found"}), 404
    return jsonify(generate_pipeline_steps(img))

@app.route("/api/upload/pipeline")
def api_upload_pipeline():
    img = pil_open_upload()
    if img is None: return jsonify({"error": "no upload"}), 404
    return jsonify(generate_pipeline_steps(img))


@app.route("/api/report-image/<filename>")
def api_report_image(filename):
    """Serve the resized OCT that GPT-5 actually saw, for pixel-perfect ROI alignment."""
    from werkzeug.utils import secure_filename
    safe_name = secure_filename(filename)
    p = GPT5_CACHE_DIR / safe_name
    if not p.exists() or not safe_name.endswith(".png"):
        abort(404)
    return send_file(p, mimetype="image/png")


@app.route("/api/upload/report")
def api_upload_report():
    img = pil_open_upload()
    if img is None:
        return jsonify({"error": "no upload"}), 404
    force = request.args.get("force", "0") == "1"
    report = generate_clinical_report(img, force=force)
    return jsonify(report)


@app.route("/api/sepia/<int:idx>")
def api_sepia(idx):
    img = pil_open_idx(idx)
    if img is None:
        return jsonify({"error": "image not found"}), 404
    pred, _ = classify_pil(img, fallback_seed=idx)
    sepia = compute_sepia(img, pred)
    if sepia is None:
        return jsonify({
            "configured": False,
            "predicted_class": pred,
            "error": "SEPIA not configured. Add normal_center.npy and sadvt_sepia_summary.csv to project root."
        })
    sepia["predicted_class"] = pred
    return jsonify(sepia)

@app.route("/api/upload/sepia")
def api_upload_sepia():
    img = pil_open_upload()
    if img is None:
        return jsonify({"error": "no upload"}), 404
    pred, _ = classify_pil(img, fallback_seed=99)
    sepia = compute_sepia(img, pred)
    if sepia is None:
        return jsonify({
            "configured": False,
            "predicted_class": pred,
            "error": "SEPIA not configured."
        })
    sepia["predicted_class"] = pred
    return jsonify(sepia)


@app.route("/api/cache/clear", methods=["POST", "GET"])
def api_cache_clear():
    """Wipe the GPT-5 cache directory (called on every dashboard page load)."""
    cleared = 0
    if GPT5_CACHE_DIR.exists():
        for f in GPT5_CACHE_DIR.iterdir():
            if f.is_file():
                try:
                    f.unlink()
                    cleared += 1
                except Exception:
                    pass
    return jsonify({"cleared": cleared})


@app.route("/api/status")
def api_status():
    return jsonify({
        "torch": TORCH_AVAILABLE,
        "scipy_skimage": SCIPY_AVAILABLE,
        "matplotlib": MPL_AVAILABLE,
        "cv2": CV2_AVAILABLE,
        "classifier_loaded": classifier is not None,
        "segmenter_loaded": segmenter is not None,
        "tta_enabled": True,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
