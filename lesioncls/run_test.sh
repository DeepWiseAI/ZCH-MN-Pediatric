#!/bin/bash

# 定义固定的公共参数
JSON_PATH="./ZCH_test.json"
ROOT_PATH="/mnt/LiverGroup/wangshuxin/SkinPro/dataset/ZCH-Data-new/ZCH-Data-test"
SEG_PATH="/mnt/LiverGroup/wangshuxin/SkinPro/dataset/ZCH-Data-new/ZCH-Data-test-seg"
FOLD=0

# 解释器：默认 python，可覆盖，例如
#   PY=/mnt/LiverGroup/wangshuxin/envs/totalseg310/bin/python bash run_test.sh
PY=${PY:-python}

# 仅包含 manuscript 报道的 7 个骨干；TransMIL 用 run_test_transmil.sh
MODELS=("resnet50" "resnet101" "densenet121" "densenet161" "efficientnet_b0" "efficientnet_b1" "vit_b_16")

# 循环依次运行每个模型
for MODEL in "${MODELS[@]}"
do
    echo "=========================================================="
    echo "正在启动测试，当前模型: ${MODEL}"
    echo "=========================================================="
    
    "$PY" test.py \
        --json_path "$JSON_PATH" \
        --root_path "$ROOT_PATH" \
        --seg_path "$SEG_PATH" \
        --fold "$FOLD" \
        --which_model "$MODEL"
        
    # 检查上一步 Python 命令是否成功执行
    if [ $? -eq 0 ]; then
        echo "模型 ${MODEL} 测试运行成功！"
    else
        echo "警告: 模型 ${MODEL} 运行过程中出错，将继续尝试下一个模型。"
    fi
    
    echo -e "\n"
done

echo "所有指定的模型测试已全部运行完毕！"
