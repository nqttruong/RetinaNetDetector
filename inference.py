"""
End-to-end inference:
  mhd_path → [Preprocess] → [RetinaNet 3D] → bboxes → [Crop 64³] → [3D CNN] → risk scores

Usage:
    python inference.py --mhd /path/to/scan.mhd \
                        --det_ckpt output/checkpoints/retinanet_best.pth \
                        --cls_ckpt output/checkpoints/cls_best.pth
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

import config as cfg
from preprocess import (
    load_mhd, resample_image, clip_and_normalize,
    world_to_voxel, voxel_to_world,
)
from train_detection  import build_retinanet
from train_classifier import NoduleRiskCNN, crop_from_detections
from lung_segmentation import segment_lung_mask, filter_candidates_by_mask
import SimpleITK as sitk


def load_detector(ckpt_path, device):
    detector = build_retinanet(device)
    state    = torch.load(ckpt_path, map_location=device)

    # Xử lý cả 2 format
    if isinstance(state, dict) and "model" in state:
        detector.network.load_state_dict(state["model"])
        print(f"Loaded epoch {state.get('epoch', '?')} | recall={state.get('best_recall', '?'):.4f}")
    else:
        detector.network.load_state_dict(state)

    detector.eval()
    print(f"Detector loaded: {ckpt_path}")
    return detector


def load_classifier(ckpt_path, device):
    model = NoduleRiskCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f"Classifier loaded: {ckpt_path}")
    return model

@torch.no_grad()
def run_inference(mhd_path, detector, classifier, device, det_patch_size=cfg.DET_PATCH_SIZE):
    # 1. Preprocess
    sitk_img = resample_image(load_mhd(mhd_path), cfg.TARGET_SPACING)
    origin   = np.array(sitk_img.GetOrigin())
    spacing  = np.array(sitk_img.GetSpacing())
    vol_zyx  = clip_and_normalize(sitk.GetArrayFromImage(sitk_img))
    Z, Y, X  = vol_zyx.shape
    print(f"Volume shape (ZYX): {vol_zyx.shape}")

    pX, pY, pZ = det_patch_size
    pX = min(pX, X); pY = min(pY, Y); pZ = min(pZ, Z)

    stride_x = pX // 2
    stride_y = pY // 2
    stride_z = pZ // 2

    xs = list(range(0, max(X-pX, 0)+1, stride_x)) or [0]
    ys = list(range(0, max(Y-pY, 0)+1, stride_y)) or [0]
    zs = list(range(0, max(Z-pZ, 0)+1, stride_z)) or [0]
    print(f"Sliding-window: {len(xs)*len(ys)*len(zs)} patches ...")

    detector.eval()
    all_boxes  = []
    all_scores = []

    # 2. Sliding window detection
    for ox in xs:
        for oy in ys:
            for oz in zs:
                patch = vol_zyx[oz:oz+pZ, oy:oy+pY, ox:ox+pX]
                if patch.shape != (pZ, pY, pX):
                    pad = np.zeros((pZ, pY, pX), dtype=np.float32)
                    pad[:patch.shape[0],:patch.shape[1],:patch.shape[2]] = patch
                    patch = pad

                t = torch.from_numpy(patch).float()
                t = t.permute(2,1,0).unsqueeze(0).unsqueeze(0).to(device)

                with torch.no_grad():
                    pred = detector([t[0]])

                boxes  = pred[0].get("box",          torch.zeros(0,6)).cpu().numpy()
                scores = pred[0].get("label_scores", torch.zeros(0)).cpu().numpy()

                for box, score in zip(boxes, scores):
                    if score < cfg.DET_SCORE_THR:
                        continue
                    all_boxes.append([
                        box[0]+ox, box[1]+oy, box[2]+oz,
                        box[3]+ox, box[4]+oy, box[5]+oz
                    ])
                    all_scores.append(float(score))

    # 3. NMS
    if all_boxes:
        boxes_t  = torch.tensor(all_boxes,  dtype=torch.float32)
        scores_t = torch.tensor(all_scores, dtype=torch.float32)
        keep     = _nms3d(boxes_t, scores_t, iou_thresh=cfg.DET_NMS_THR)
        all_boxes  = boxes_t[keep].numpy().tolist()
        all_scores = scores_t[keep].numpy().tolist()

    print(f"Detected {len(all_boxes)} candidate(s) after NMS")

    # =================================================

    print("Segmenting lung ...")
    lung_mask = segment_lung_mask(vol_zyx)

    all_boxes_filtered = filter_candidates_by_mask(all_boxes, lung_mask)
    all_scores = [s for b, s in zip(all_boxes, all_scores) if b in all_boxes_filtered]
    all_boxes  = all_boxes_filtered
    print(f"After lung mask: {len(all_boxes)} candidates")

    if not all_boxes:
        return []

    # 4. Crop 64³ patches
    patches = crop_from_detections(vol_zyx, all_boxes, patch_size=cfg.PATCH_SIZE)

    # 5. Classify risk — build results list HERE
    results = []
    for box, patch, score in zip(all_boxes, patches, all_scores):
        t = torch.from_numpy(patch.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = classifier(t)
        prob_malignant = F.softmax(logit, dim=1)[0, 1].item()

        center_vox   = np.array([(box[0]+box[3])/2, (box[1]+box[4])/2, (box[2]+box[5])/2])
        center_world = voxel_to_world(center_vox, origin, spacing)
        diameter_mm  = ((box[3]-box[0]) + (box[4]-box[1]) + (box[5]-box[2])) / 3.0

        results.append({
            "center_world_xyz": center_world.tolist(),
            "center_vox_xyz":   center_vox.tolist(),
            "diameter_mm":      round(diameter_mm, 2),
            "det_score":        round(float(score), 4),
            "risk_score":       round(prob_malignant, 4),
            "risk_label":       "malignant" if prob_malignant >= 0.5 else "benign",
        })

    # 6. Sort và lấy top 20
    results.sort(key=lambda r: -r["risk_score"])
    results = results[:20]

    print("\n=== Nodule Detection Results ===")
    for i, r in enumerate(results, 1):
        print(f"  #{i:02d} | center={[round(v,1) for v in r['center_world_xyz']]} mm | "
              f"diam={r['diameter_mm']:.1f}mm | "
              f"det={r['det_score']:.3f} | "
              f"risk={r['risk_score']:.3f} ({r['risk_label']})")
    return vol_zyx, results

def _nms3d(boxes, scores, iou_thresh=0.1):
    """Simple greedy NMS for 3D boxes."""
    if boxes.numel() == 0:
        return torch.tensor([], dtype=torch.long)
    order = scores.argsort(descending=True)
    keep  = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest     = order[1:]
        iou_vals = torch.tensor(
            [_iou3d_t(boxes[i], boxes[j]) for j in rest],
            dtype=torch.float32,
        )
        order = rest[iou_vals <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long)


def _iou3d_t(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1]); iz1 = max(b1[2], b2[2])
    ix2 = min(b1[3], b2[3]); iy2 = min(b1[4], b2[4]); iz2 = min(b1[5], b2[5])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1) * max(0, iz2-iz1)
    v1 = (b1[3]-b1[0]) * (b1[4]-b1[1]) * (b1[5]-b1[2])
    v2 = (b2[3]-b2[0]) * (b2[4]-b2[1]) * (b2[5]-b2[2])
    union = v1 + v2 - inter
    return float(inter / union) if union > 0 else 0.0


# inference.py — trong main()
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhd",        default=None, help="Path to .mhd file")
    parser.add_argument("--dicom_dir",  default=None, help="Thư mục chứa DICOM series")
    parser.add_argument("--det_ckpt",   default=f"{cfg.CKPT_DIR}/retinanet_best.pth")
    parser.add_argument("--cls_ckpt",   default=f"{cfg.CKPT_DIR}/cls_best.pth")
    args = parser.parse_args()

    device     = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")
    detector   = load_detector(args.det_ckpt, device)
    classifier = load_classifier(args.cls_ckpt, device)

    # Xử lý input
    if args.dicom_dir:
        # Convert DICOM → .mhd tạm thời
        import tempfile, os
        tmp_mhd = os.path.join(tempfile.mkdtemp(), "scan.mhd")
        from preprocess import dicom_to_mhd
        mhd_path = dicom_to_mhd(args.dicom_dir, tmp_mhd)
        print(f"Converted DICOM → {mhd_path}")
    elif args.mhd:
        mhd_path = args.mhd
    else:
        raise ValueError("Cần --mhd hoặc --dicom_dir")

    results = run_inference(mhd_path, detector, classifier, device)

