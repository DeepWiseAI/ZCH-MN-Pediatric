#!/bin/bash
# TransMIL counterpart of run_test.sh. The other backbones average the images of a
# lesion; TransMIL consumes them as a bag of instances, so it has its own entry
# point but the same JSON / root / seg layout and the same output folder.

set -u

JSON_PATH="./ZCH_test.json"
ROOT_PATH="/mnt/LiverGroup/wangshuxin/SkinPro/dataset/ZCH-Data-new/ZCH-Data-test"
SEG_PATH="/mnt/LiverGroup/wangshuxin/SkinPro/dataset/ZCH-Data-new/ZCH-Data-test-seg"
FOLD=0

# Interpreter: defaults to python, override when it is not on PATH, e.g.
#   PY=/mnt/LiverGroup/wangshuxin/envs/totalseg310/bin/python bash run_test_transmil.sh
PY=${PY:-python}

# Backbone feature extractor: torchvision resnet50 weights, or leave empty when the
# TransMIL checkpoint already bundles the backbone state dict.
BACKBONE_CKPT=""
CKPT="ckpts_new_splites/transmil_best.pth"

if [ -n "$BACKBONE_CKPT" ]; then
    "$PY" test_transmil.py \
        --json_path "$JSON_PATH" \
        --root_path "$ROOT_PATH" \
        --seg_path "$SEG_PATH" \
        --fold "$FOLD" \
        --ckpt "$CKPT" \
        --backbone_ckpt "$BACKBONE_CKPT"
else
    "$PY" test_transmil.py \
        --json_path "$JSON_PATH" \
        --root_path "$ROOT_PATH" \
        --seg_path "$SEG_PATH" \
        --fold "$FOLD" \
        --ckpt "$CKPT"
fi

if [ $? -eq 0 ]; then
    echo "TransMIL test finished"
else
    echo "TransMIL test failed"
    exit 1
fi
