

import argparse
import os
import time
import json
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import (
    RetinaNet,
    resnet_fpn_feature_extractor,
)
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.networks.nets import resnet50
from monai.utils import set_determinism

import config as cfg
from dataset import make_detection_loaders


# ─── Build model ──────────────────────────────────────────────────────────────

def build_retinanet(device):
    backbone = resnet50(
        pretrained=False,
        n_input_channels=1,
        conv1_t_stride=[2, 2, 2],
        conv1_t_size=[7, 7, 7],
        feed_forward=False,
    )

    returned_layers = [1, 2, 3]

    feature_extractor = resnet_fpn_feature_extractor(
        backbone=backbone,
        spatial_dims=3,
        pretrained_backbone=False,
        returned_layers=returned_layers,
        trainable_backbone_layers=5,
    )

    anchor_generator = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[1, 2, 4, 8],
        base_anchor_shapes=[[4,4,4],[6,6,6],[10,10,10],[14,14,14]],
    )

    num_anchors = anchor_generator.num_anchors_per_location()[0]
    retinanet = RetinaNet(
        spatial_dims=3,
        num_classes=cfg.NUM_CLASSES,
        num_anchors=num_anchors,
        feature_extractor=feature_extractor,
        size_divisible=32,
    )

    detector = RetinaNetDetector(
        network=retinanet,
        anchor_generator=anchor_generator,
        debug=False,
    )

    # ── THAY ATSS bằng IoU matcher ──────────────────────────────
    detector.set_regular_matcher(
        fg_iou_thresh=0.3,   # nodule nhỏ → threshold thấp
        bg_iou_thresh=0.1,
    )
    # ────────────────────────────────────────────────────────────

    detector.set_hard_negative_sampler(
        batch_size_per_image=64,
        positive_fraction=0.5,
        pool_size=20,
        min_neg=16,
    )
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(
        score_thresh=cfg.DET_SCORE_THR,
        topk_candidates_per_level=cfg.DET_TOPK,
        nms_thresh=cfg.DET_NMS_THR,
        detections_per_img=300,
    )
    detector.set_cls_loss(nn.BCEWithLogitsLoss(reduction="mean"))
    detector.set_box_regression_loss(
        nn.SmoothL1Loss(beta=1.0/9.0, reduction="mean"),
        encode_gt=True,
        decode_pred=False,
    )

    return detector.to(device)

# ─── FROC metric ──────────────────────────────────────────────────────────────

def compute_recall_at_fps(all_gt_boxes, all_pred_boxes, all_pred_scores,
                           fps_levels=[0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]):
    """
    LUNA16 official metric: TP khi pred center nằm trong radius của GT.
    KHÔNG dùng IoU — nodule nhỏ 5vox vs anchor 13vox → IoU max 0.057 < 0.1.
    """
    total_gt = sum(len(b) for b in all_gt_boxes)
    n_scans  = len(all_gt_boxes)
    if total_gt == 0:
        return {}

    preds = []
    for i, (bxs, scs) in enumerate(zip(all_pred_boxes, all_pred_scores)):
        for b, s in zip(bxs, scs):
            preds.append((float(s), i, b))
    preds.sort(key=lambda x: -x[0])

    tp_count = fp_count = 0
    matched  = [set() for _ in range(n_scans)]
    recalls_at = {}

    for score, scan_idx, pred_box in preds:
        pred_cx = (pred_box[0] + pred_box[3]) / 2
        pred_cy = (pred_box[1] + pred_box[4]) / 2
        pred_cz = (pred_box[2] + pred_box[5]) / 2

        hit = False
        for gi, gt_box in enumerate(all_gt_boxes[scan_idx]):
            if gi in matched[scan_idx]:
                continue
            gt_cx = (gt_box[0] + gt_box[3]) / 2
            gt_cy = (gt_box[1] + gt_box[4]) / 2
            gt_cz = (gt_box[2] + gt_box[5]) / 2
            gt_r  = max(gt_box[3]-gt_box[0],
                        gt_box[4]-gt_box[1],
                        gt_box[5]-gt_box[2]) / 2

            dist = ((pred_cx-gt_cx)**2 +
                    (pred_cy-gt_cy)**2 +
                    (pred_cz-gt_cz)**2) ** 0.5
            if dist <= gt_r:
                tp_count += 1
                matched[scan_idx].add(gi)
                hit = True
                break

        if not hit:
            fp_count += 1

        fps = fp_count / n_scans
        for fp_lvl in fps_levels:
            if fp_lvl not in recalls_at and fps >= fp_lvl:
                recalls_at[fp_lvl] = tp_count / total_gt

    last = tp_count / total_gt
    for fp_lvl in fps_levels:
        recalls_at.setdefault(fp_lvl, last)

    return recalls_at


def _iou3d(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1]); iz1 = max(b1[2], b2[2])
    ix2 = min(b1[3], b2[3]); iy2 = min(b1[4], b2[4]); iz2 = min(b1[5], b2[5])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1) * max(0, iz2-iz1)
    v1 = (b1[3]-b1[0]) * (b1[4]-b1[1]) * (b1[5]-b1[2])
    v2 = (b2[3]-b2[0]) * (b2[4]-b2[1]) * (b2[5]-b2[2])
    union = v1 + v2 - inter
    return inter / union if union > 0 else 0.0


# ─── Train / Val loops ────────────────────────────────────────────────────────

def train_one_epoch(detector, loader, optimizer, scaler, device, epoch):
    detector.train()
    total_loss = total_cls = total_reg = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch+1:03d} [Train]", leave=True,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for batch in pbar:
        images = batch["image"]
        boxes  = batch["box"]
        labels = batch["label"]

        image_list  = [images[i].to(device) for i in range(images.shape[0])]
        target_list = [
            {"box": boxes[i].to(device), "label": labels[i].to(device)}
            for i in range(images.shape[0])
        ]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=cfg.AMP):
            losses = detector(image_list, target_list)
            loss   = losses["classification"] + losses["box_regression"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(detector.network.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_cls  += losses["classification"].item()
        total_reg  += losses["box_regression"].item()
        n_batches  += 1

        # Hiện loss realtime trên thanh progress
        pbar.set_postfix({
            "loss": f"{total_loss/n_batches:.4f}",
            "cls":  f"{total_cls/n_batches:.4f}",
            "reg":  f"{total_reg/n_batches:.4f}",
        })

    return {
        "loss":     total_loss / max(n_batches, 1),
        "cls_loss": total_cls  / max(n_batches, 1),
        "reg_loss": total_reg  / max(n_batches, 1),
    }


@torch.no_grad()
def validate(detector, loader, device):
    detector.eval()
    from preprocess import load_annotations, find_all_mhd, preprocess_series
    import numpy as np

    ann_df    = load_annotations(cfg.ANNOTATIONS_CSV)
    all_paths = find_all_mhd(cfg.DATA_ROOT, cfg.SUBSETS)
    val_paths = [p for p in all_paths if f"subset{cfg.VAL_FOLD}" in p]

    all_gt_boxes, all_pred_boxes, all_pred_scores = [], [], []

    pbar = tqdm(val_paths, desc="           [Val]  ", leave=True,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for path in pbar:
        data    = preprocess_series(path, ann_df,
                                    new_spacing=cfg.TARGET_SPACING,
                                    hu_min=cfg.HU_MIN, hu_max=cfg.HU_MAX)
        vol_zyx = data["image"]
        gt_boxes= data["boxes"]
        Z,Y,X   = vol_zyx.shape
        pX,pY,pZ= cfg.DET_PATCH_SIZE
        pX=min(pX,X); pY=min(pY,Y); pZ=min(pZ,Z)

        scan_gt_boxes   = []
        scan_pred_boxes = []
        scan_pred_scores= []
        offset = [0, 0, 0]  # global offset tracker

        # Lấy TẤT CẢ nodules — mỗi nodule 1 patch
        nodules_to_check = gt_boxes if len(gt_boxes) > 0 else [None]

        for ni, b0 in enumerate(nodules_to_check):
            if b0 is None:
                ox = (X-pX)//2; oy = (Y-pY)//2; oz = (Z-pZ)//2
            else:
                cx=int((b0[0]+b0[3])/2); cy=int((b0[1]+b0[4])/2); cz=int((b0[2]+b0[5])/2)
                ox=int(np.clip(cx-pX//2,0,X-pX))
                oy=int(np.clip(cy-pY//2,0,Y-pY))
                oz=int(np.clip(cz-pZ//2,0,Z-pZ))

            patch = vol_zyx[oz:oz+pZ, oy:oy+pY, ox:ox+pX]
            if patch.shape != (pZ,pY,pX):
                pad=np.zeros((pZ,pY,pX),dtype=np.float32)
                pad[:patch.shape[0],:patch.shape[1],:patch.shape[2]]=patch
                patch=pad

            t = torch.from_numpy(patch).float().permute(2,1,0).unsqueeze(0).unsqueeze(0).to(device)
            
            
            preds = detector([t[0]])

            pred_b = preds[0].get("box",          torch.zeros(0,6)).cpu().numpy()
            pred_s = preds[0].get("label_scores", torch.zeros(0)).cpu().numpy()

            # Shift predictions về global coords
            if len(pred_b) > 0:
                pred_b[:,0]+=ox; pred_b[:,3]+=ox
                pred_b[:,1]+=oy; pred_b[:,4]+=oy
                pred_b[:,2]+=oz; pred_b[:,5]+=oz
                scan_pred_boxes.extend(pred_b.tolist())
                scan_pred_scores.extend(pred_s.tolist())

        # GT boxes ở global coords
        scan_gt_boxes = gt_boxes.tolist() if len(gt_boxes) > 0 else []

        all_gt_boxes.append(scan_gt_boxes)
        all_pred_boxes.append(scan_pred_boxes)
        all_pred_scores.append(scan_pred_scores)

    detector.train()

    total_gt   = sum(len(b) for b in all_gt_boxes)
    total_pred = sum(len(b) for b in all_pred_boxes)
    print(f"  [debug] total_gt={total_gt} total_pred={total_pred} score_thr={cfg.DET_SCORE_THR}")

    froc = compute_recall_at_fps(all_gt_boxes, all_pred_boxes, all_pred_scores)
    mean_recall = float(np.mean(list(froc.values()))) if froc else 0.0
    return {"froc": froc, "mean_recall": mean_recall}


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    set_determinism(seed=cfg.SEED)
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tr_loader, val_loader = make_detection_loaders(cfg.DATA_ROOT, cfg.SUBSETS)
    detector  = build_retinanet(device)
    n_params  = sum(p.numel() for p in detector.network.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    optimizer = AdamW(detector.network.parameters(), lr=1e-4, weight_decay=1e-5)

    # T_max = args.epochs, KHÔNG dùng cfg.DET_EPOCHS
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler    = torch.amp.GradScaler("cuda", enabled=cfg.AMP)

    start_epoch = 0
    best_recall = 0.0
    history     = []

    ckpt_path = os.path.join(cfg.CKPT_DIR, "retinanet_best.pth")
    last_path = os.path.join(cfg.CKPT_DIR, "retinanet_last.pth")

    if args.resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)

        # Xử lý cả 2 format: dict đầy đủ và weights trực tiếp
        if isinstance(ckpt, dict) and "model" in ckpt:
            # Format đầy đủ (retinanet_last.pth)
            detector.network.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            best_recall = ckpt.get("best_recall", 0.0)
        else:
            # Chỉ có weights (retinanet_best.pth được copy thành last)
            detector.network.load_state_dict(ckpt)
            start_epoch = 0
            best_recall = 0.0

        print(f"Resumed from epoch {start_epoch}, lr={scheduler.get_last_lr()[0]:.2e}")
    
    for epoch in range(start_epoch, cfg.DET_EPOCHS):
        t0 = time.time()

        tr_metrics  = train_one_epoch(detector, tr_loader, optimizer, scaler, device, epoch)
        val_metrics = validate(detector, val_loader, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr      = scheduler.get_last_lr()[0]

        froc_str = ", ".join(f"{v:.3f}" for v in val_metrics["froc"].values())
        print(
            f"Epoch {epoch+1:03d}/{cfg.DET_EPOCHS} | "
            f"loss={tr_metrics['loss']:.4f} "
            f"cls={tr_metrics['cls_loss']:.4f} "
            f"reg={tr_metrics['reg_loss']:.4f} | "
            f"recall@FP=[{froc_str}] mean={val_metrics['mean_recall']:.4f} | "
            f"lr={lr:.2e} | {elapsed:.1f}s"
        )

        history.append({"epoch": epoch+1, **tr_metrics, **val_metrics, "lr": lr})
        with open(os.path.join(cfg.LOG_DIR, "det_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        torch.save({
            "epoch":       epoch,
            "model":       detector.network.state_dict(),
            "optimizer":   optimizer.state_dict(),
            "scheduler":   scheduler.state_dict(),
            "scaler":      scaler.state_dict(),
            "best_recall": best_recall,
        }, ckpt_path)

        if val_metrics["mean_recall"] > best_recall:
            best_recall = val_metrics["mean_recall"]
            torch.save(detector.network.state_dict(), ckpt_path)
            print(f"  ★ Best model saved (recall={best_recall:.4f})")

    print(f"\nDone. Best mean recall: {best_recall:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=cfg.DET_EPOCHS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg.DET_EPOCHS = args.epochs
    main(args)
