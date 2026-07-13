"""
Preprocessing for LUNA16
  1. Load .mhd with SimpleITK
  2. Clip HU to [-1000, 400]
  3. Resample to 1 mm isotropic
  4. Normalize to [0, 1]
  5. Return numpy array + metadata (origin, spacing, direction)
"""

import os
import numpy as np
import SimpleITK as sitk
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List


# ─── Low-level helpers ────────────────────────────────────────────────────────

def load_mhd(path: str) -> sitk.Image:
    return sitk.ReadImage(path)


def resample_image(
    image: sitk.Image,
    new_spacing: List[float] = [1.0, 1.0, 1.0],
    interpolator=sitk.sitkLinear,
) -> sitk.Image:
    original_spacing = list(image.GetSpacing())
    original_size    = list(image.GetSize())

    new_size = [
        int(round(osz * osp / nsp))
        for osz, osp, nsp in zip(original_size, original_spacing, new_spacing)
    ]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(image.GetPixelIDValue())
    resample.SetInterpolator(interpolator)
    return resample.Execute(image)


def clip_and_normalize(arr: np.ndarray, hu_min=-1000, hu_max=400) -> np.ndarray:
    arr = arr.astype(np.float32)
    arr = np.clip(arr, hu_min, hu_max)
    arr = (arr - hu_min) / (hu_max - hu_min)  # → [0, 1]
    return arr


def world_to_voxel(coord_world: np.ndarray, origin: np.ndarray,
                    spacing: np.ndarray) -> np.ndarray:
    """Convert world (mm) → voxel index (after resampling to 1mm)."""
    return np.round((coord_world - origin) / spacing).astype(int)


def voxel_to_world(coord_voxel: np.ndarray, origin: np.ndarray,
                    spacing: np.ndarray) -> np.ndarray:
    return coord_voxel * spacing + origin


# ─── Annotation loading ───────────────────────────────────────────────────────

def load_annotations(csv_path: str) -> pd.DataFrame:
    """
    Returns DataFrame with columns:
      seriesuid, coordX, coordY, coordZ, diameter_mm
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df


def get_annotations_for_series(df: pd.DataFrame, seriesuid: str) -> List[Dict]:
    """
    Return list of {'world': np.array([x,y,z]), 'diameter_mm': float}
    """
    rows = df[df["seriesuid"] == seriesuid]
    annotations = []
    for _, row in rows.iterrows():
        annotations.append({
            "world": np.array([row["coordX"], row["coordY"], row["coordZ"]], dtype=np.float64),
            "diameter_mm": float(row["diameter_mm"]),
        })
    return annotations


# ─── Bounding-box helpers ─────────────────────────────────────────────────────

def annotation_to_bbox(
    ann: Dict,
    origin: np.ndarray,
    spacing: np.ndarray,
) -> np.ndarray:
    """
    Convert annotation (world coord + diameter_mm) to voxel bbox.
    Returns [x1, y1, z1, x2, y2, z2] in voxel space (1mm isotropic).
    MONAI detection uses (x1,y1,z1,x2,y2,z2) format.
    """
    center_vox = world_to_voxel(ann["world"], origin, spacing)
    radius_vox = ann["diameter_mm"] / (2.0 * spacing)   # element-wise

    x1 = center_vox[0] - radius_vox[0]
    y1 = center_vox[1] - radius_vox[1]
    z1 = center_vox[2] - radius_vox[2]
    x2 = center_vox[0] + radius_vox[0]
    y2 = center_vox[1] + radius_vox[1]
    z2 = center_vox[2] + radius_vox[2]

    return np.array([x1, y1, z1, x2, y2, z2], dtype=np.float32)


# ─── Full preprocessing for a single series ──────────────────────────────────

def preprocess_series(
    mhd_path: str,
    ann_df: pd.DataFrame,
    new_spacing: List[float] = [1.0, 1.0, 1.0],
    hu_min: float = -1000,
    hu_max: float  =  400,
) -> Dict:
    """
    Returns dict:
      image      : np.ndarray float32 [D, H, W]  normalized [0,1]
      boxes      : np.ndarray float32 [N, 6]      voxel bboxes
      labels     : np.ndarray int64   [N]          all 0 (nodule)
      origin     : np.ndarray [3]
      spacing    : np.ndarray [3]
      seriesuid  : str
    """
    seriesuid = Path(mhd_path).stem

    # --- load & resample
    sitk_img = load_mhd(mhd_path)
    sitk_img = resample_image(sitk_img, new_spacing)

    origin  = np.array(sitk_img.GetOrigin(),  dtype=np.float64)   # (x,y,z)
    spacing = np.array(sitk_img.GetSpacing(), dtype=np.float64)   # after resample → [1,1,1]

    arr = sitk.GetArrayFromImage(sitk_img)   # SimpleITK: [z, y, x]
    arr = clip_and_normalize(arr, hu_min, hu_max)

    # --- annotations → bboxes (in voxel xyz)
    anns  = get_annotations_for_series(ann_df, seriesuid)
    boxes, labels = [], []
    for ann in anns:
        bbox = annotation_to_bbox(ann, origin, spacing)
        # clip to volume
        vol_shape_xyz = np.array([arr.shape[2], arr.shape[1], arr.shape[0]])
        bbox[0:3] = np.clip(bbox[0:3], 0, vol_shape_xyz - 1)
        bbox[3:6] = np.clip(bbox[3:6], 0, vol_shape_xyz - 1)
        if np.all(bbox[3:6] > bbox[0:3]):   # valid bbox
            boxes.append(bbox)
            labels.append(0)

    boxes  = np.array(boxes,  dtype=np.float32) if boxes  else np.zeros((0, 6), dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)   if labels else np.zeros((0,),   dtype=np.int64)

    return {
        "image":     arr,          # [z, y, x]
        "boxes":     boxes,        # [N, 6]  (x1,y1,z1,x2,y2,z2)
        "labels":    labels,       # [N]
        "origin":    origin,
        "spacing":   spacing,
        "seriesuid": seriesuid,
    }


# ─── Scan all subsets ─────────────────────────────────────────────────────────

def find_all_mhd(data_root: str, subsets: List[str]) -> List[str]:
    paths = []
    for sub in subsets:
        folder = os.path.join(data_root, sub)
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.endswith(".mhd"):
                    paths.append(os.path.join(folder, f))
    return paths


def load_dicom_series(dicom_dir: str) -> sitk.Image:
    """
    Load toàn bộ DICOM series từ 1 thư mục → sitk.Image 3D.
    dicom_dir: thư mục chứa các file .dcm của 1 series
    """
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(dicom_dir)
    if not dicom_files:
        raise ValueError(f"Không tìm thấy DICOM files trong: {dicom_dir}")
    reader.SetFileNames(dicom_files)
    image = reader.Execute()
    return image


def dicom_to_mhd(dicom_dir: str, out_mhd_path: str) -> str:
    """
    Convert DICOM series → .mhd file.
    Trả về path của file .mhd đã tạo.
    """
    image = load_dicom_series(dicom_dir)
    sitk.WriteImage(image, out_mhd_path)
    print(f"Saved: {out_mhd_path}")
    return out_mhd_path

if __name__ == "__main__":
    import config as cfg

    ann_df = load_annotations(cfg.ANNOTATIONS_CSV)
    mhd_paths = find_all_mhd(cfg.DATA_ROOT, cfg.SUBSETS)
    print(f"Total series: {len(mhd_paths)}")

    # smoke test on first series
    sample = preprocess_series(mhd_paths[0], ann_df)
    print(f"Image shape : {sample['image'].shape}")
    print(f"Num nodules : {len(sample['boxes'])}")
    print(f"Boxes       : {sample['boxes']}")
