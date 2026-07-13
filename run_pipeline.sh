#!/bin/bash
# ============================================================
# LUNA16 Full Pipeline — Setup & Training
# ============================================================
set -e

LUNA_ROOT="/mnt/data/truongnq/luna16"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [0] Install dependencies ==="
pip install \
    monai[all]==1.3.2 \
    SimpleITK \
    scikit-learn \
    pandas \
    torch torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu118

# MONAI detection extras (from GitHub if not in pip release)
pip install "monai[detection]" || true

echo ""
echo "=== [1] Smoke-test preprocessing ==="
cd "$SCRIPT_DIR"
python preprocess.py

echo ""
echo "=== [2] Train RetinaNet 3D detector ==="
python train_detection.py \
    --epochs 100

echo ""
echo "=== [3] Extract 64³ patches & train risk classifier ==="
python train_classifier.py \
    --generate_patches \
    --epochs 50

echo ""
echo "=== [4] Sample inference ==="
# Pick the first .mhd from subset0 as a demo
SAMPLE_MHD=$(find "${LUNA_ROOT}/subset0/subset0" -name "*.mhd" | head -1)
python inference.py \
    --mhd "$SAMPLE_MHD" \
    --det_ckpt "${LUNA_ROOT}/output/checkpoints/retinanet_best.pth" \
    --cls_ckpt "${LUNA_ROOT}/output/checkpoints/cls_best.pth"

echo ""
echo "✓ Pipeline complete."
