"""
Lung Segmentation Module
Tách vùng phổi từ CT scan để loại bỏ FP ngoài phổi (xương, mạch máu lớn, thành ngực)

Pipeline:
  1. HU threshold → binary mask (air = 1)
  2. Remove background (connected component lớn nhất = air ngoài cơ thể)
  3. Giữ 2 lá phổi (2 connected components lớn nhất còn lại)
  4. Morphological closing để lấp lỗ hổng
  5. Dilate mask ra ~5mm để không bỏ sót nodule sát thành phổi
"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

def segment_lung_mask(vol_zyx, spacing_mm=1.0, dilation_mm=3.0):
    from scipy import ndimage
    Z, Y, X = vol_zyx.shape

    # ── Bước 1: Tách BODY khỏi background air bên ngoài ────────────────────
    # Body = tất cả voxel > 0.10 (HU > -860), background air = voxel < 0.10
    body_binary = (vol_zyx > 0.10).astype(np.uint8)

    # Closing để lấp khe hở nhỏ trên body
    struct = ndimage.generate_binary_structure(3, 2)
    body_binary = ndimage.binary_closing(body_binary, structure=struct,
                                          iterations=5).astype(np.uint8)

    # Lấy body = component lớn nhất
    labeled_body, n_body = ndimage.label(body_binary)
    if n_body == 0:
        return np.ones((Z,Y,X), dtype=np.float32)

    sizes = ndimage.sum(body_binary, labeled_body, range(1, n_body+1))
    body_label = np.argmax(sizes) + 1
    body_mask  = (labeled_body == body_label).astype(np.uint8)
    print(f"  Body volume: {body_mask.sum() * spacing_mm**3 / 1000:.0f} cc")

    # ── Bước 2: Trong body, tìm vùng tối = phổi ─────────────────────────────
    # Dark voxels trong body = phổi (HU < -500, norm < 0.357)
    lung_air = ((vol_zyx < 0.36) & (body_mask == 1)).astype(np.uint8)

    # Fill holes từng slice
    for z in range(Z):
        lung_air[z] = ndimage.binary_fill_holes(lung_air[z]).astype(np.uint8)

    # ── Bước 3: Connected components trong body ──────────────────────────────
    struct6 = ndimage.generate_binary_structure(3, 1)
    labeled_lung, n_lung = ndimage.label(lung_air, structure=struct6)
    print(f"  Found {n_lung} air regions inside body")

    if n_lung == 0:
        return body_mask.astype(np.float32)

    # Lấy 2 component lớn nhất = 2 lá phổi
    sizes_lung = ndimage.sum(lung_air, labeled_lung, range(1, n_lung+1))
    top_labels = np.argsort(sizes_lung)[::-1][:3] + 1   # top 3

    mask = np.zeros((Z,Y,X), dtype=np.uint8)
    min_vol = 200000   # 200cc minimum
    kept = 0
    for lid in top_labels:
        vol_cc = sizes_lung[lid-1] * spacing_mm**3 / 1000
        if vol_cc > 200:
            mask[labeled_lung == lid] = 1
            print(f"  Component {lid}: {vol_cc:.0f} cc → giữ")
            kept += 1
        else:
            print(f"  Component {lid}: {vol_cc:.0f} cc → bỏ (quá nhỏ)")
        if kept >= 2:
            break

    if kept == 0:
        print("  ⚠ Không tìm được phổi")
        return body_mask.astype(np.float32)

    # ── Bước 4: Closing + fill + dilate ─────────────────────────────────────
    mask = ndimage.binary_closing(mask, structure=struct, iterations=5).astype(np.uint8)
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)

    dil = int(dilation_mm / spacing_mm)
    mask = ndimage.binary_dilation(mask, structure=struct,
                                    iterations=dil).astype(np.float32)

    print(f"  Final lung mask: {mask.mean()*100:.1f}% of volume")
    return mask


def apply_lung_mask(vol_zyx: np.ndarray, mask: np.ndarray,
                    fill_value: float = 0.0) -> np.ndarray:
    """
    Apply lung mask lên volume — vùng ngoài phổi set về fill_value.
    fill_value=0.0 tương đương HU=-1000 (air hoàn toàn).
    """
    masked = vol_zyx.copy()
    masked[mask == 0] = fill_value
    return masked


def filter_candidates_by_mask(boxes: list, mask: np.ndarray,
                               min_overlap: float = 0.3) -> list:
    """
    Lọc detection candidates: chỉ giữ boxes có center nằm trong lung mask.

    Args:
        boxes      : list of [x1,y1,z1,x2,y2,z2]
        mask       : lung mask [Z,Y,X]
        min_overlap: tỷ lệ overlap tối thiểu với mask

    Returns:
        filtered boxes
    """
    Z, Y, X = mask.shape
    filtered = []

    for box in boxes:
        x1, y1, z1, x2, y2, z2 = [int(v) for v in box]

        # Center point check
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        cz = int((z1 + z2) / 2)

        cx = np.clip(cx, 0, X-1)
        cy = np.clip(cy, 0, Y-1)
        cz = np.clip(cz, 0, Z-1)

        # Nếu center nằm trong phổi → giữ lại
        if mask[cz, cy, cx] > 0:
            filtered.append(box)

    return filtered


def visualize_lung_mask(vol_zyx, mask, out_path="lung_mask_check.png"):
    """Visualize lung mask overlay lên CT để kiểm tra."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z, Y, X = vol_zyx.shape
    mid_z = Z // 2
    mid_y = Y // 2
    mid_x = X // 2

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor="#0d1117")

    views = [
        ("Axial CT",      vol_zyx[mid_z, :, :], mask[mid_z, :, :]),
        ("Coronal CT",    vol_zyx[:, mid_y, :], mask[:, mid_y, :]),
        ("Sagittal CT",   vol_zyx[:, :, mid_x], mask[:, :, mid_x]),
    ]

    for col, (title, slc, msk) in enumerate(views):
        # Raw CT
        axes[0, col].imshow(slc, cmap="gray", vmin=0, vmax=1, aspect="equal")
        axes[0, col].set_title(f"{title}", color="white", fontsize=11)
        axes[0, col].axis("off")

        # CT + mask overlay
        axes[1, col].imshow(slc, cmap="gray", vmin=0, vmax=1, aspect="equal")
        axes[1, col].imshow(msk, cmap="Greens", alpha=0.3, aspect="equal")
        axes[1, col].set_title(f"{title} + mask", color="white", fontsize=11)
        axes[1, col].axis("off")

    for ax in axes.flat:
        ax.set_facecolor("#0d1117")

    plt.suptitle("Lung Mask Verification", color="white", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"Lung mask visualization: {out_path}")


if __name__ == "__main__":
    """Test lung segmentation trên 1 CT scan."""
    import argparse
    import sys
    sys.path.insert(0, ".")
    from preprocess import load_mhd, resample_image, clip_and_normalize
    import config as cfg
    import SimpleITK as sitk

    parser = argparse.ArgumentParser()
    parser.add_argument("--mhd", required=True)
    parser.add_argument("--out", default="lung_mask_check.png")
    args = parser.parse_args()

    print("Loading CT ...")
    sitk_img = resample_image(load_mhd(args.mhd), cfg.TARGET_SPACING)
    vol_zyx  = clip_and_normalize(sitk.GetArrayFromImage(sitk_img))
    print(f"Volume shape: {vol_zyx.shape}")

    print("Segmenting lung ...")
    mask = segment_lung_mask(vol_zyx)
    print(f"Mask coverage: {mask.mean()*100:.1f}% of volume")

    visualize_lung_mask(vol_zyx, mask, args.out)
    print(f"Done! Check: {args.out}")