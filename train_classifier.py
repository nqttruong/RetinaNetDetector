"""
Stage 2: 3D CNN Risk Classifier
  Input : 64³ patch cropped from detector output
  Output: binary (malignant / benign) or 5-class Lung-RADS score

Usage:
    python train_classifier.py --generate_patches
    python train_classifier.py
"""

import argparse
import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score
import SimpleITK as sitk

import config as cfg
from preprocess import (
    load_annotations,
    find_all_mhd,
    load_mhd,
    resample_image,
    clip_and_normalize,
    world_to_voxel,
)
from dataset import LUNA16ClassificationDataset


# ─── Temperature cho calibration ─────────────────────────────────────────────
# Dùng khi validate và inference để tránh overconfident prediction
CLS_TEMPERATURE = getattr(cfg, "CLS_TEMPERATURE", 2.0)


# ─── 3D CNN architecture ─────────────────────────────────────────────────────

class ConvBnRelu3d(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class ResBlock3d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = ConvBnRelu3d(ch, ch)
        self.c2 = nn.Sequential(
            nn.Conv3d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm3d(ch),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.c2(self.c1(x)) + x)


class NoduleRiskCNN(nn.Module):
    """
    Lightweight 3D CNN for 64³ → binary risk.
    ~2M parameters, fast to train.
    """
    def __init__(self, num_classes=2):
        super().__init__()
        self.encoder = nn.Sequential(
            # 64³ → 32³
            ConvBnRelu3d(1,   32, k=3, s=2, p=1),
            ResBlock3d(32),
            # 32³ → 16³
            ConvBnRelu3d(32,  64, k=3, s=2, p=1),
            ResBlock3d(64),
            ResBlock3d(64),
            # 16³ → 8³
            ConvBnRelu3d(64, 128, k=3, s=2, p=1),
            ResBlock3d(128),
            ResBlock3d(128),
            # 8³ → 4³
            ConvBnRelu3d(128, 256, k=3, s=2, p=1),
            ResBlock3d(256),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x)
        return self.head(x)


# ─── Patch extraction from ground-truth ──────────────────────────────────────

def extract_patches_from_gt(
    data_root: str,
    subsets,
    patch_size: int = cfg.PATCH_SIZE,
    margin: float   = 0.3,
    neg_per_pos: int = 3,
) -> list:
    """
    Extract 64³ patches around all annotated nodules (pos)
    and random non-nodule locations (neg) from candidates.csv.
    Returns list of {'image': np.array [P,P,P], 'label': 0/1}.
    """
    import random
    ann_df  = load_annotations(cfg.ANNOTATIONS_CSV)
    cand_df = pd.read_csv(cfg.CANDIDATES_CSV)
    cand_df.columns = cand_df.columns.str.strip()

    all_paths   = find_all_mhd(data_root, subsets)
    uid_to_path = {os.path.splitext(os.path.basename(p))[0]: p for p in all_paths}

    samples = []
    P = patch_size

    for uid, group in ann_df.groupby("seriesuid"):
        if uid not in uid_to_path:
            continue
        sitk_img = resample_image(load_mhd(uid_to_path[uid]))
        origin   = np.array(sitk_img.GetOrigin())
        spacing  = np.array(sitk_img.GetSpacing())
        vol      = clip_and_normalize(sitk.GetArrayFromImage(sitk_img))
        Z, Y, X  = vol.shape

        for _, row in group.iterrows():
            cx, cy, cz = world_to_voxel(
                np.array([row.coordX, row.coordY, row.coordZ]), origin, spacing
            )
            patch = _safe_crop(vol, cx, cy, cz, P)
            if patch is not None:
                samples.append({"image": patch, "label": 1})

        neg_cands = cand_df[(cand_df.seriesuid == uid) & (cand_df["class"] == 0)]
        neg_cands = neg_cands.sample(min(len(neg_cands), neg_per_pos * len(group)))
        for _, row in neg_cands.iterrows():
            cx, cy, cz = world_to_voxel(
                np.array([row.coordX, row.coordY, row.coordZ]), origin, spacing
            )
            patch = _safe_crop(vol, cx, cy, cz, P)
            if patch is not None:
                samples.append({"image": patch, "label": 0})

    pos = sum(s["label"] for s in samples)
    print(f"Patches extracted — pos: {pos}, neg: {len(samples)-pos}, total: {len(samples)}")
    return samples


def _safe_crop(vol, cx, cy, cz, P):
    """Crop P³ patch centered on (cx,cy,cz) from vol [Z,Y,X]."""
    Z, Y, X = vol.shape
    half = P // 2

    x1, x2 = cx - half, cx + half
    y1, y2 = cy - half, cy + half
    z1, z2 = cz - half, cz + half

    if x1 >= 0 and y1 >= 0 and z1 >= 0 and x2 <= X and y2 <= Y and z2 <= Z:
        return vol[z1:z2, y1:y2, x1:x2].copy()

    pad = np.zeros((P, P, P), dtype=np.float32)
    sx1, sx2 = max(x1, 0), min(x2, X)
    sy1, sy2 = max(y1, 0), min(y2, Y)
    sz1, sz2 = max(z1, 0), min(z2, Z)

    if sx2 <= sx1 or sy2 <= sy1 or sz2 <= sz1:
        return pad

    dx1 = sx1 - x1;  dx2 = dx1 + (sx2 - sx1)
    dy1 = sy1 - y1;  dy2 = dy1 + (sy2 - sy1)
    dz1 = sz1 - z1;  dz2 = dz1 + (sz2 - sz1)

    pad[dz1:dz2, dy1:dy2, dx1:dx2] = vol[sz1:sz2, sy1:sy2, sx1:sx2]
    return pad


# ─── Crop patches from detector output (inference) ───────────────────────────

def crop_from_detections(vol_zyx, pred_boxes, patch_size=cfg.PATCH_SIZE):
    """
    vol_zyx   : np.ndarray [Z, Y, X]
    pred_boxes: list of [x1,y1,z1,x2,y2,z2]
    Returns   : list of np.ndarray [P, P, P]
    """
    patches = []
    for box in pred_boxes:
        cx = int((box[0] + box[3]) / 2)
        cy = int((box[1] + box[4]) / 2)
        cz = int((box[2] + box[5]) / 2)
        patch = _safe_crop(vol_zyx, cx, cy, cz, patch_size)
        patches.append(patch)
    return patches


# ─── DataLoader ───────────────────────────────────────────────────────────────

def make_cls_loaders(samples):
    n     = len(samples)
    split = int(0.8 * n)
    idx   = np.random.permutation(n)
    tr_s  = [samples[i] for i in idx[:split]]
    val_s = [samples[i] for i in idx[split:]]

    # FIX #2: Chỉ dùng WeightedRandomSampler, KHÔNG kết hợp với class_weight trong loss
    # để tránh double-compensate làm model over-correct
    labels  = [s["label"] for s in tr_s]
    counts  = np.bincount(labels)
    weights = [1.0 / counts[l] for l in labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_s), replacement=True)

    tr_ds  = LUNA16ClassificationDataset(tr_s,  augment=True)
    val_ds = LUNA16ClassificationDataset(val_s, augment=False)

    tr_loader  = DataLoader(
        tr_ds,  batch_size=cfg.CLS_BATCH_SIZE,
        sampler=sampler,        # dùng sampler → KHÔNG dùng shuffle=True
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.CLS_BATCH_SIZE,
        shuffle=False, num_workers=cfg.NUM_WORKERS, pin_memory=True,
    )
    return tr_loader, val_loader


# ─── Training ─────────────────────────────────────────────────────────────────

def train_cls_epoch(model, loader, optimizer, scaler, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=cfg.AMP):
            logits = model(imgs)
            loss   = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate_cls(model, loader, criterion, device, temperature=CLS_TEMPERATURE):
    """
    FIX #3: Dùng temperature scaling khi tính probability để tránh
    overconfident prediction làm AUC bị inflate giả.
    """
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_probs, all_labels = [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with autocast(enabled=cfg.AMP):
            logits = model(imgs)
            # Loss dùng logit gốc (không temperature) để gradient đúng
            loss   = criterion(logits, labels)

        # FIX #3: Temperature scaling chỉ khi tính probability/AUC
        probs = F.softmax(logits / temperature, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return total_loss / total, correct / total, auc


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- generate or load patches
    patch_cache = os.path.join(cfg.CACHE_DIR, "cls_patches.npz")
    if args.generate_patches or not os.path.exists(patch_cache):
        print("Extracting patches from GT annotations ...")
        samples = extract_patches_from_gt(cfg.DATA_ROOT, cfg.SUBSETS)
        images  = np.stack([s["image"] for s in samples])
        labels  = np.array([s["label"] for s in samples])
        np.savez_compressed(patch_cache, images=images, labels=labels)
        print(f"Saved patch cache: {patch_cache}")
    else:
        data    = np.load(patch_cache)
        images, labels = data["images"], data["labels"]
        samples = [{"image": images[i], "label": labels[i]} for i in range(len(labels))]
        print(f"Loaded {len(samples)} cached patches")

    tr_loader, val_loader = make_cls_loaders(samples)

    model    = NoduleRiskCNN(num_classes=2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # FIX #1 + #2: Bỏ pos_weight vô dụng, dùng CrossEntropyLoss thuần
    # vì WeightedRandomSampler đã xử lý class imbalance rồi.
    # Không dùng thêm class weight trong loss để tránh double-compensate.
    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.CLS_LR,
        weight_decay=cfg.CLS_WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.CLS_EPOCHS, eta_min=1e-7)
    scaler    = GradScaler(enabled=cfg.AMP)

    best_auc  = 0.0
    ckpt_path = os.path.join(cfg.CKPT_DIR, "cls_best.pth")
    history   = []

    print(f"\nTraining {cfg.CLS_EPOCHS} epochs | temperature={CLS_TEMPERATURE}")
    print("-" * 70)

    for epoch in range(cfg.CLS_EPOCHS):
        t0 = time.time()
        tr_loss, tr_acc          = train_cls_epoch(
            model, tr_loader, optimizer, scaler, criterion, device
        )
        va_loss, va_acc, va_auc  = validate_cls(
            model, val_loader, criterion, device, temperature=CLS_TEMPERATURE
        )
        scheduler.step()

        elapsed = time.time() - t0
        lr      = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch+1:03d}/{cfg.CLS_EPOCHS} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.4f} va_auc={va_auc:.4f} | "
            f"lr={lr:.2e} | {elapsed:.1f}s"
        )

        history.append({
            "epoch":   epoch + 1,
            "tr_loss": tr_loss, "tr_acc": tr_acc,
            "va_loss": va_loss, "va_acc": va_acc, "va_auc": va_auc,
        })
        with open(os.path.join(cfg.LOG_DIR, "cls_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        if va_auc > best_auc:
            best_auc = va_auc
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ★ Best model saved (AUC={best_auc:.4f})")

    print(f"\nDone. Best AUC: {best_auc:.4f}  →  {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate_patches", action="store_true",
                        help="Extract 64³ patches from CT volumes (slow, do once)")
    parser.add_argument("--epochs", type=int, default=cfg.CLS_EPOCHS)
    parser.add_argument("--temperature", type=float, default=CLS_TEMPERATURE,
                        help=f"Temperature scaling cho calibration (default={CLS_TEMPERATURE})")
    args = parser.parse_args()

    cfg.CLS_EPOCHS  = args.epochs
    CLS_TEMPERATURE = args.temperature

    main(args)