"""
Visualize inference results: axial/coronal/sagittal slices + bbox overlay
Usage:
    python visualize_inference.py --mhd scan.mhd --det_ckpt ... --cls_ckpt ... --out_dir output/vis
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import SimpleITK as sitk
from pathlib import Path

import config as cfg
from preprocess import load_mhd, resample_image, clip_and_normalize, voxel_to_world
from train_detection import build_retinanet
from train_classifier import NoduleRiskCNN, crop_from_detections
from inference import run_inference, load_detector, load_classifier

def risk_color(score):
    if score >= 0.7: return "#ff4757", "HIGH"
    if score >= 0.4: return "#ffa502", "MED"
    return "#2ed573", "LOW"
def visualize(vol_zyx, results, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    Z, Y, X = vol_zyx.shape

    # ── Overview: lấy slice của nodule nguy hiểm nhất ────────────────────────
    if results:
        best = results[0]
        best_z = int(np.clip(best["center_vox_xyz"][2], 0, Z-1))  # ← z index
        best_y = int(np.clip(best["center_vox_xyz"][1], 0, Y-1))  # ← y index  
        best_x = int(np.clip(best["center_vox_xyz"][0], 0, X-1))  # ← x index
    else:
        best_x, best_y, best_z = X//2, Y//2, Z//2

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="#0d1117")

    # Axial = z slice của nodule #1
    ax = axes[0]
    ax.set_facecolor("#0d1117")
    ax.imshow(vol_zyx[best_z, :, :], cmap="gray", vmin=0, vmax=1, aspect="equal")
    ax.set_title(f"Axial (z={best_z})", color="white", fontsize=11)
    ax.axis("off")

    # Coronal = y slice của nodule #1
    ax = axes[1]
    ax.set_facecolor("#0d1117")
    ax.imshow(vol_zyx[:, best_y, :], cmap="gray", vmin=0, vmax=1, aspect="equal")
    ax.set_title(f"Coronal (y={best_y})", color="white", fontsize=11)
    ax.axis("off")

    # Sagittal = x slice của nodule #1
    ax = axes[2]
    ax.set_facecolor("#0d1117")
    ax.imshow(vol_zyx[:, :, best_x], cmap="gray", vmin=0, vmax=1, aspect="equal")
    ax.set_title(f"Sagittal (x={best_x})", color="white", fontsize=11)
    ax.axis("off")

    # Vẽ nodules — chỉ vẽ trên slice chứa nodule, tránh label chồng chéo
    for ni, r in enumerate(results):
        cx = int(r["center_vox_xyz"][0])
        cy = int(r["center_vox_xyz"][1])
        cz = int(r["center_vox_xyz"][2])
        col, label = risk_color(r["risk_score"])
        rx = ry = max(int(r["diameter_mm"] / 2), 5)

        # Axial: chỉ vẽ nếu z gần slice hiện tại
        if abs(cz - best_z) <= 5:
            e = patches.Ellipse((cx, cy), rx*2, ry*2,
                                 linewidth=2, edgecolor=col, facecolor="none")
            axes[0].add_patch(e)
            axes[0].text(cx + rx + 3, cy,
                         f"#{ni+1} {r['risk_score']:.2f}",
                         color=col, fontsize=8, va="center",
                         bbox=dict(facecolor="#000000cc", edgecolor="none", pad=1))

        # Coronal: chỉ vẽ nếu y gần slice hiện tại
        if abs(cy - best_y) <= 5:
            e = patches.Ellipse((cx, cz), rx*2, ry*2,
                                 linewidth=2, edgecolor=col, facecolor="none")
            axes[1].add_patch(e)
            axes[1].text(cx + rx + 3, cz,
                         f"#{ni+1} {r['risk_score']:.2f}",
                         color=col, fontsize=8, va="center",
                         bbox=dict(facecolor="#000000cc", edgecolor="none", pad=1))

        # Sagittal: chỉ vẽ nếu x gần slice hiện tại
        if abs(cx - best_x) <= 5:
            e = patches.Ellipse((cy, cz), rx*2, ry*2,
                                 linewidth=2, edgecolor=col, facecolor="none")
            axes[2].add_patch(e)
            axes[2].text(cy + rx + 3, cz,
                         f"#{ni+1} {r['risk_score']:.2f}",
                         color=col, fontsize=8, va="center",
                         bbox=dict(facecolor="#000000cc", edgecolor="none", pad=1))

    plt.tight_layout()
    overview_path = os.path.join(out_dir, f"{name}_overview.png")
    plt.savefig(overview_path, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"Saved: {overview_path}")

    # ── Detail: từng nodule top 5 ────────────────────────────────────────────
    for ni, r in enumerate(results[:5]):
        cx = int(np.clip(r["center_vox_xyz"][0], 0, X-1))
        cy = int(np.clip(r["center_vox_xyz"][1], 0, Y-1))
        cz = int(np.clip(r["center_vox_xyz"][2], 0, Z-1))
        col, label = risk_color(r["risk_score"])
        pad = 50

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0d1117")
        view_data = [
            ("Axial",    vol_zyx[cz, :, :],  cy, cx),
            ("Coronal",  vol_zyx[:, cy, :],  cz, cx),
            ("Sagittal", vol_zyx[:, :, cx],  cz, cy),
        ]

        for ax, (title, slc, c0, c1) in zip(axes, view_data):
            ax.set_facecolor("#0d1117")
            # Crop zoom around nodule
            r0  = max(c0-pad, 0);  r1  = min(c0+pad, slc.shape[0])
            c0s = max(c1-pad, 0);  c1s = min(c1+pad, slc.shape[1])
            crop = slc[r0:r1, c0s:c1s]
            ax.imshow(crop, cmap="gray", vmin=0, vmax=1, aspect="equal")
            ax.set_title(f"{title} — nodule #{ni+1}", color="white", fontsize=10)
            ax.axis("off")

            # Crosshair + ellipse
            lc0 = c0 - r0;  lc1 = c1 - c0s
            ax.axhline(lc0, color=col, linewidth=0.8, alpha=0.5)
            ax.axvline(lc1, color=col, linewidth=0.8, alpha=0.5)
            radius = max(int(r["diameter_mm"] / 2), 4)
            e = patches.Ellipse((lc1, lc0), radius*2, radius*2,
                                 linewidth=2.5, edgecolor=col, facecolor="none")
            ax.add_patch(e)

        fig.suptitle(
            f"#{ni+1} | {label} | risk={r['risk_score']:.1%} | "
            f"Ø{r['diameter_mm']:.1f}mm | det={r['det_score']:.3f}",
            color=col, fontsize=13, fontweight="bold"
        )
        plt.tight_layout()
        path = os.path.join(out_dir, f"{name}_nodule{ni+1:02d}_{label.lower()}.png")
        plt.savefig(path, dpi=130, bbox_inches="tight", facecolor="#0d1117")
        plt.close()
        print(f"Saved: {path}")

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector   = load_detector(args.det_ckpt, device)
    classifier = load_classifier(args.cls_ckpt, device)

    result = run_inference(args.mhd, detector, classifier, device)
    if not result:
        print("Không phát hiện nodule nào.")
        return

    vol_zyx, nodules = result
    name = Path(args.mhd).stem[:20]
    visualize(vol_zyx, nodules, args.out_dir, name)
    print(f"\nDone! Xem kết quả tại: {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mhd",      required=True)
    parser.add_argument("--det_ckpt", default=f"{cfg.CKPT_DIR}/retinanet_best.pth")
    parser.add_argument("--cls_ckpt", default=f"{cfg.CKPT_DIR}/cls_best.pth")
    parser.add_argument("--out_dir",  default="output/vis")
    args = parser.parse_args()
    main(args)
