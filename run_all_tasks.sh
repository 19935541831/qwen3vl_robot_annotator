#!/bin/bash

# 设置 dataset 目录（相对于当前脚本或当前工作目录）
DATASET_DIR="dataset"

# 检查 dataset 目录是否存在
if [ ! -d "$DATASET_DIR" ]; then
    echo "错误: dataset 目录不存在: $(pwd)/$DATASET_DIR"
    exit 1
fi

# 定义要处理的任务列表
TASKS=(
    "put_object_cabinet"
    "pick_dual_bottles"
)

# 遍历任务列表
for dirname in "${TASKS[@]}"; do
    task_name="$dirname/aloha-agilex_clean_50"
    
    # 检查任务目录是否存在
    if [ ! -d "$DATASET_DIR/$dirname" ]; then
        echo "警告: 任务目录不存在，跳过: $task_name"
        continue
    fi
    
    echo "=================================================="
    echo "处理任务: $task_name"
    echo "=================================================="
    
   
    ./process_annotation_complete.sh --task_name "$task_name"
    

    if [ $? -ne 0 ]; then
        echo "警告: 任务 $task_name 失败，继续下一个..."
    fi
done

echo "所有任务执行完毕。"