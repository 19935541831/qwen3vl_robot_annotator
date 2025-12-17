# src/postprocessor.py
import json
import logging
import re
from typing import Any, Optional, Dict, List, Union
import h5py
import json
import numpy as np
from pathlib import Path

def safe_parse_json(json_string: str, default: Any = None) -> Optional[Any]:
    """
    安全地解析 JSON 字符串，处理各种可能的格式问题
    
    Args:
        json_string: 要解析的 JSON 字符串
        default: 解析失败时返回的默认值
    
    Returns:
        解析后的 Python 对象，如果失败则返回默认值
    """
    if not json_string or not isinstance(json_string, str):
        logging.warning(f"Invalid JSON input: {json_string}")
        return default
    
    # 预处理：去除可能的 Markdown 代码块标记
    cleaned_string = json_string.strip()
    
    # 移除 ```json ``` 或 ``` 标记
    if cleaned_string.startswith('```'):
        # 找到第一个 ``` 后的内容
        parts = cleaned_string.split('```', 2)
        if len(parts) >= 2:
            content = parts[1].strip()
            # 如果第一行是 'json'，则取下一行
            if content.startswith('json'):
                content = '\n'.join(content.split('\n')[1:]).strip()
            cleaned_string = content
    
    # 移除可能的前缀说明文字
    # 匹配类似 "Here is the JSON response:" 后的内容
    json_match = re.search(r'\{.*\}|\[.*\]', cleaned_string, re.DOTALL)
    if json_match:
        cleaned_string = json_match.group(0)
    
    # 清理字符串：移除多余的空格和换行
    cleaned_string = cleaned_string.strip()
    
    # 确保字符串以 { 或 [ 开头，以 } 或 ] 结尾
    if not (cleaned_string.startswith(('{', '[')) and cleaned_string.endswith(('}', ']'))):
        logging.warning(f"String doesn't look like valid JSON: {cleaned_string[:100]}...")
        return default
    
    try:
        # 尝试解析 JSON
        result = json.loads(cleaned_string)
        return result
    except json.JSONDecodeError as e:
        logging.error(f"JSON decode error: {e}")
        logging.debug(f"Problematic JSON string: {cleaned_string[:200]}...")
        
        # 尝试更宽松的解析方法
        return _lenient_json_parse(cleaned_string, default)
    except Exception as e:
        logging.error(f"Unexpected error during JSON parsing: {e}")
        return default


def _lenient_json_parse(json_string: str, default: Any = None) -> Optional[Any]:
    """
    尝试更宽松的 JSON 解析方法，处理一些常见的格式错误
    """
    # 尝试修复常见的 JSON 问题
    try:
        # 修复单引号问题
        fixed_string = json_string.replace("'", '"')
        
        # 尝试移除尾随逗号
        fixed_string = re.sub(r',(\s*[}\]])', r'\1', fixed_string)
        
        # 尝试移除注释（简单版本）
        fixed_string = re.sub(r'//.*?$', '', fixed_string, flags=re.MULTILINE)
        fixed_string = re.sub(r'/\*.*?\*/', '', fixed_string, flags=re.DOTALL)
        
        return json.loads(fixed_string.strip())
    except:
        return default


def safe_parse_annotation_response(response: str) -> Dict[str, Any]:
    """
    专门用于解析标注响应的函数，确保返回正确的格式
    
    Args:
        response: 模型返回的原始响应字符串
    
    Returns:
        解析后的字典，包含 left_arm_action 和 right_arm_action
    """
    parsed = safe_parse_json(response)
    
    if not isinstance(parsed, dict):
        logging.warning(f"Response is not a dict, using default format: {parsed}")
        return {
            "left_arm_action": "",
            "right_arm_action": ""
        }
    
    # 确保返回的字典包含必要的字段
    result = {
        "left_arm_action": parsed.get("left_arm_action", ""),
        "right_arm_action": parsed.get("right_arm_action", "")
    }
    
    # 添加其他可能的字段
    for key, value in parsed.items():
        if key not in result:
            result[key] = value
    
    return result



def convert_to_subtask_sequence(all_frames: list) -> list:
    """
    将 SubtaskAnnotator 输出的 all_frames 转换为新格式。
    - 合并连续相同的 subtask（形成逻辑子任务序列）
    - 每帧映射到其所属的逻辑子任务段
    
    Args:
        all_frames: list of dict, 每帧包含 'frame_id', 'subtask', 
                    'left_arm_discription', 'right_arm_discription' 等
        
    Returns:
        list of dict, 每帧包含：
            - frame_id
            - total_subtasks: 合并连续重复后的子任务列表（如 ["grasp", "place", "grasp"]）
            - current_subtask: 当前帧的原始 subtask（未合并）
            - current_subtask_index: 所属逻辑段的索引（0-based）
            - remaining_subtasks: 从当前逻辑段到结尾的子任务列表
            - moving_instruction: 合并左右臂描述
    """
    if not all_frames:
        return []

    # Step 1: 构建逻辑子任务序列（合并连续重复）
    total_subtasks = []
    frame_to_logical_index = []  # 记录每一帧对应的逻辑索引

    prev_subtask = None
    logical_idx = -1

    for frame in all_frames:
        sub = frame["subtask"]
        if sub != prev_subtask:
            total_subtasks.append(sub)
            logical_idx += 1
            prev_subtask = sub
        frame_to_logical_index.append(logical_idx)

    # Step 2: 构建输出
    result = []
    for i, frame in enumerate(all_frames):
        logical_idx = frame_to_logical_index[i]
        current_sub = frame["subtask"]

        # 合并左右臂指令
        left_desc = frame.get("left_arm_discription", "").strip()
        right_desc = frame.get("right_arm_discription", "").strip()
        instructions = [s for s in [left_desc, right_desc] if s]
        moving_instruction = " ".join(instructions) if instructions else "No action."

        new_frame = {
            "frame_id": frame["frame_id"],
            "total_subtasks": total_subtasks,  # 共享同一个逻辑序列
            "current_subtask": current_sub,
            "current_subtask_index": logical_idx,
            "remaining_subtasks": total_subtasks[logical_idx:],
            "moving_instruction": moving_instruction
        }
        result.append(new_frame)

    return result


def save_annotations_to_hdf5(enhanced_annotations, scene_description, hdf5_path):
    """
    Save enhanced frame-level annotations and a global scene description to an HDF5 file.

    Args:
        enhanced_annotations (list[dict]): List of annotation dicts with keys:
            - "frame_id" (ignored)
            - "total_subtasks"
            - "current_subtask"
            - "current_subtask_index"
            - "remaining_subtasks"
            - "moving_instruction"
        scene_description (str): Global scene-level description.
        hdf5_path (str or Path): Output HDF5 file path.
    """
    if not enhanced_annotations:
        raise ValueError("Input annotation list is empty.")

    # Ensure output directory exists
    Path(hdf5_path).parent.mkdir(parents=True, exist_ok=True)

    # Extract shared total_subtasks (assume same across all frames)
    total_subtasks = enhanced_annotations[0]["total_subtasks"]

    # Prepare per-frame arrays
    current_subtasks = []
    current_subtask_indices = []
    remaining_subtasks_str = []
    moving_instructions = []

    for ann in enhanced_annotations:
        current_subtasks.append(ann["current_subtask"])
        current_subtask_indices.append(ann["current_subtask_index"])
        remaining_subtasks_str.append(json.dumps(ann["remaining_subtasks"], ensure_ascii=False))
        moving_instructions.append(ann["moving_instruction"])

    # Convert to numpy arrays
    current_subtasks = np.array(current_subtasks, dtype=object)
    current_subtask_indices = np.array(current_subtask_indices, dtype=np.int32)
    remaining_subtasks_str = np.array(remaining_subtasks_str, dtype=object)
    moving_instructions = np.array(moving_instructions, dtype=object)

    # Write to HDF5
    with h5py.File(hdf5_path, "w") as f:
        # Global scalar: scene description
        f.create_dataset(
            "scene_description",
            data=np.array(scene_description, dtype=object),
            dtype=h5py.string_dtype(encoding='utf-8')
        )

        # Global array: total_subtasks (list of strings)
        f.create_dataset(
            "total_subtasks",
            data=np.array(total_subtasks, dtype=object),
            dtype=h5py.string_dtype(encoding='utf-8')
        )

        # Per-frame fields
        f.create_dataset(
            "current_subtask",
            data=current_subtasks,
            dtype=h5py.string_dtype(encoding='utf-8')
        )
        f.create_dataset(
            "current_subtask_index",
            data=current_subtask_indices,
            dtype=np.int32
        )
        f.create_dataset(
            "remaining_subtasks",
            data=remaining_subtasks_str,
            dtype=h5py.string_dtype(encoding='utf-8')
        )
        f.create_dataset(
            "moving_instruction",
            data=moving_instructions,
            dtype=h5py.string_dtype(encoding='utf-8')
        )

    print(f"Saved HDF5 to: {hdf5_path}")