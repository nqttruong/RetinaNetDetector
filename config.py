"""
LUNA16 Pipeline Configuration
Pipeline: .mhd → Preprocess → RetinaNet3D → bbox → Crop 64³ → 3D CNN → risk
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_ROOT       = "/media/truong/01DBB45ECE0C4E00/dl/data_luna"
SUBSETS         = [f"subset{i}/subset{i}" for i in range(5)]   # subset0..4
ANNOTATIONS_CSV = os.path.join(DATA_ROOT, "annotations.csv")
CANDIDATES_CSV  = os.path.join(DATA_ROOT, "candidates.csv")

OUTPUT_ROOT     = os.path.join(DATA_ROOT, "output")
CACHE_DIR       = os.path.join(OUTPUT_ROOT, "cache")
CKPT_DIR        = os.path.join(OUTPUT_ROOT, "checkpoints")
LOG_DIR         = os.path.join(OUTPUT_ROOT, "logs")

# ─── Preprocessing ────────────────────────────────────────────────────────────
HU_MIN          = -1000        # lung window min
HU_MAX          =  400         # lung window max
TARGET_SPACING  = [1.0, 1.0, 1.0]   # mm isotropic

# ─── Detection (RetinaNet 3D) ─────────────────────────────────────────────────
DET_PATCH_SIZE  = [192, 192, 96]    # input size for detector
DET_BATCH_SIZE  = 1
DET_EPOCHS      = 100
DET_LR          = 1e-4
DET_SCORE_THR   = 0.05
DET_NMS_THR     = 0.05
DET_TOPK        = 300

# anchor sizes (in voxels after 1mm resampling, covers 3–30 mm nodules)
# Sửa thành - ĐÚNG (3D spherical anchors)
ANCHOR_SIZES = [[4,4,4], [6,6,6], [10,10,10], [14,14,14]]

ANCHOR_RATIOS   = [[1.0]]            # spherical anchors → ratio 1
ANCHOR_SCALES   = [[1.0, 1.26, 1.587]]

FEATURE_MAP_CHANNELS = 256
NUM_CLASSES     = 1                  # nodule vs background

# ─── Classification (3D CNN) ──────────────────────────────────────────────────
PATCH_SIZE      = 64               # 64³ crop around each detected nodule
CLS_BATCH_SIZE  = 16
CLS_EPOCHS      = 50
CLS_LR          = 1e-4
CLS_WEIGHT_DECAY= 1e-5

# positive patch = annotation within 6 mm
POS_IOU_THR     = 0.5
NEG_IOU_THR     = 0.1

# ─── Training misc ────────────────────────────────────────────────────────────
SEED            = 42
NUM_WORKERS     = 1
VAL_FOLD        = 4                  # subset4 → validation
DEVICE          = "cuda"
AMP             = False               # mixed precision

for d in [OUTPUT_ROOT, CACHE_DIR, CKPT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)
