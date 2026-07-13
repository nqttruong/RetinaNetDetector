"""
LUNA16 Dataset - không cache volume vào RAM, load từng cái khi cần.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict
# Thêm vào cuối dataset.py

from monai import transforms as T
import config as cfg
from preprocess import (
    load_annotations, find_all_mhd, preprocess_series,
)


class LUNA16DetectionDataset(Dataset):
    def __init__(self, mhd_paths, ann_df, patch_size=None, augment=True):
        self.mhd_paths  = mhd_paths
        self.ann_df     = ann_df
        self.patch_size = patch_size or cfg.DET_PATCH_SIZE  # [X, Y, Z]
        self.augment    = augment
        # KHÔNG cache — load trực tiếp từ disk mỗi lần

    def __len__(self):
        return len(self.mhd_paths)

    def __getitem__(self, idx):
        data    = preprocess_series(
            self.mhd_paths[idx], self.ann_df,
            new_spacing=cfg.TARGET_SPACING,
            hu_min=cfg.HU_MIN, hu_max=cfg.HU_MAX,
        )
        vol_zyx = data["image"]
        boxes   = data["boxes"]
        Z, Y, X = vol_zyx.shape

        pX, pY, pZ = self.patch_size
        pX = min(pX, X); pY = min(pY, Y); pZ = min(pZ, Z)

        if self.augment:
            # Khi train: LUÔN center vào nodule nếu có
            if len(boxes) > 0:
                # Random chọn 1 nodule làm tâm
                b   = boxes[np.random.randint(len(boxes))]
                cx  = int((b[0]+b[3])/2)
                cy  = int((b[1]+b[4])/2)
                cz  = int((b[2]+b[5])/2)
                # Jitter nhỏ để augment vị trí (±10% patch size)
                jx  = np.random.randint(-pX//10, pX//10+1)
                jy  = np.random.randint(-pY//10, pY//10+1)
                jz  = np.random.randint(-pZ//10, pZ//10+1)
                ox  = int(np.clip(cx - pX//2 + jx, 0, X-pX))
                oy  = int(np.clip(cy - pY//2 + jy, 0, Y-pY))
                oz  = int(np.clip(cz - pZ//2 + jz, 0, Z-pZ))
            else:
                ox = np.random.randint(0, max(1, X-pX))
                oy = np.random.randint(0, max(1, Y-pY))
                oz = np.random.randint(0, max(1, Z-pZ))
        else:
            # Khi val: lấy center của volume
            ox = max(0, (X-pX)//2)
            oy = max(0, (Y-pY)//2)
            oz = max(0, (Z-pZ)//2)

        patch = vol_zyx[oz:oz+pZ, oy:oy+pY, ox:ox+pX].copy()
        if patch.shape != (pZ, pY, pX):
            pad = np.zeros((pZ,pY,pX), dtype=np.float32)
            pad[:patch.shape[0],:patch.shape[1],:patch.shape[2]] = patch
            patch = pad

        patch_boxes, patch_labels = self._crop_boxes(boxes, ox, oy, oz, pX, pY, pZ)

        # Augment flip
        if self.augment:
            for axis in range(3):
                if np.random.random() < 0.5:
                    patch = np.flip(patch, axis=axis).copy()

        patch_tensor = torch.from_numpy(patch).float()
        patch_tensor = patch_tensor.permute(2,1,0).unsqueeze(0)  # [1,X,Y,Z]

        return {
            "image": patch_tensor,
            "box":   torch.from_numpy(patch_boxes),
            "label": torch.from_numpy(patch_labels),
        }

    def _sample_origin(self, boxes, X, Y, Z, pX, pY, pZ):
        if len(boxes) > 0 and random.random() < 0.7:
            box = boxes[random.randint(0, len(boxes)-1)]
            cx = int((box[0]+box[3])/2)
            cy = int((box[1]+box[4])/2)
            cz = int((box[2]+box[5])/2)
            ox = int(np.clip(cx - pX//2, 0, X - pX))
            oy = int(np.clip(cy - pY//2, 0, Y - pY))
            oz = int(np.clip(cz - pZ//2, 0, Z - pZ))
        else:
            ox = random.randint(0, max(0, X-pX))
            oy = random.randint(0, max(0, Y-pY))
            oz = random.randint(0, max(0, Z-pZ))
        return ox, oy, oz

    def _crop_boxes(self, boxes, ox, oy, oz, pX, pY, pZ):
        if len(boxes) == 0:
            return np.zeros((0,6), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        kept_b, kept_l = [], []
        for box in boxes:
            x1,y1,z1,x2,y2,z2 = box
            if x2<=ox or x1>=ox+pX: continue
            if y2<=oy or y1>=oy+pY: continue
            if z2<=oz or z1>=oz+pZ: continue
            nx1=max(x1-ox,0); ny1=max(y1-oy,0); nz1=max(z1-oz,0)
            nx2=min(x2-ox,pX); ny2=min(y2-oy,pY); nz2=min(z2-oz,pZ)
            if nx2>nx1 and ny2>ny1 and nz2>nz1:
                kept_b.append([nx1,ny1,nz1,nx2,ny2,nz2])
                kept_l.append(0)
        if kept_b:
            return np.array(kept_b, dtype=np.float32), np.array(kept_l, dtype=np.int64)
        return np.zeros((0,6), dtype=np.float32), np.zeros((0,), dtype=np.int64)


def _detection_collate(batch):
    images = torch.stack([b["image"] for b in batch])
    boxes  = [b["box"]   for b in batch]
    labels = [b["label"] for b in batch]
    return {"image": images, "box": boxes, "label": labels}


def make_detection_loaders(data_root, subsets, val_fold=cfg.VAL_FOLD):
    ann_df    = load_annotations(cfg.ANNOTATIONS_CSV)
    all_paths = find_all_mhd(data_root, subsets)

    val_prefix = f"subset{val_fold}"
    val_paths  = [p for p in all_paths if val_prefix in p]
    tr_paths   = [p for p in all_paths if val_prefix not in p]

    print(f"Train series: {len(tr_paths)} | Val series: {len(val_paths)}")

    tr_ds  = LUNA16DetectionDataset(tr_paths, ann_df, augment=True)
    val_ds = LUNA16DetectionDataset(val_paths, ann_df, augment=False)

    tr_loader  = DataLoader(tr_ds,  batch_size=cfg.DET_BATCH_SIZE,
                            shuffle=True,  num_workers=0,
                            pin_memory=False, collate_fn=_detection_collate)
    val_loader = DataLoader(val_ds, batch_size=1,
                            shuffle=False, num_workers=0,
                            pin_memory=False, collate_fn=_detection_collate)
    return tr_loader, val_loader



class LUNA16ClassificationDataset(Dataset):
    """64³ patch dataset cho 3D CNN risk classifier."""

    def __init__(self, samples, augment=True):
        self.samples = samples
        self.augment = augment
        self.aug = T.Compose([
            T.RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
            T.RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
            T.RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),
            T.RandRotate90d(keys=["image"], prob=0.5, max_k=3),
            T.RandGaussianNoised(keys=["image"], prob=0.2, std=0.05),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s     = self.samples[idx]
        patch = s["image"].astype(np.float32)
        label = int(s["label"])
        patch_t = torch.from_numpy(patch).unsqueeze(0)  # [1,64,64,64]
        if self.augment:
            d = self.aug({"image": patch_t})
            patch_t = d["image"]
        return patch_t, torch.tensor(label, dtype=torch.long)
