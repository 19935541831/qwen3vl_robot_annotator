# src/two_stage_subtask_annotator.py

import os
import json
import logging
from typing import List, Dict, Any, Optional
from src.postprocessor import safe_parse_json, convert_to_subtask_sequence
from src.qwen3vl_client import Qwen3VLClient
from src.subtask_annotator_v2 import SubtaskAnnotator  

def expand_subtask_segments_to_frames(
    segments: List[Dict[str, Any]],
    raw_annotations: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    将 [{subtask, frame: [start, end]}] 转换为逐帧标注。
    """
    if not raw_annotations:
        return []

    frame_to_ann = {int(ann["frame"]): ann for ann in raw_annotations}
    all_frame_ids = sorted(frame_to_ann.keys())

    # 初始化 subtask 字典
    frame_subtasks = {fid: None for fid in all_frame_ids}

    # 填充分段覆盖的帧
    for seg in segments:
        subtask = str(seg["subtask"]).strip()
        if not subtask:
            continue
        start, end = seg["frame"]
        for fid in range(start, end + 1):
            if fid in frame_subtasks:
                frame_subtasks[fid] = subtask


    # 填充未覆盖的帧（前向填充 + 回退）
    last_valid = "perform task"
    for fid in all_frame_ids:
        current = frame_subtasks[fid]
        if current is None or current.lower() in {"", "idle", "unknown", "none", "no action", "n/a", "nothing"}:
            frame_subtasks[fid] = last_valid
        else:
            last_valid = current
    # 构建结果
    result = []
    for ann in raw_annotations:
        fid = int(ann["frame"])
        result.append({
            "frame_id": fid,
            "subtask": frame_subtasks[fid],
            "left_arm": ann.get("left_arm", ["idle"]),
            "right_arm": ann.get("right_arm", ["idle"]),
            "left_arm_discription": ann.get("left_arm_discription", "").strip(),
            "right_arm_discription": ann.get("right_arm_discription", "").strip(),
        })
    
    return convert_to_subtask_sequence(result)

class TwoStageSubtaskAnnotator(SubtaskAnnotator):
    """
    Two-stage subtask annotator:
      Stage 1: Generate a coherent high-level subtask sequence (task steps).
      Stage 2: Align each frame to the most appropriate subtask in that sequence.
    """
    # def _is_idle_segment(self, seg: Dict[str, Any]) -> bool:
    #     return seg["left_arm"][0] == "idle" and seg["right_arm"][0] == "idle"

    # def _split_actions(self, raw_annotations: list) -> list:
    #     """按连续动作分段，兼容原始 JSON"""
    #     if not raw_annotations:
    #         return []
    #     frames = [{"frame_id": int(item["frame"]), **item} for item in raw_annotations]
    #     frames.sort(key=lambda x: x["frame_id"])

    #     def get_action_key(f):
    #         return (f["left_arm"][0], f["right_arm"][0])

    #     processed = []
    #     current_start_idx = 0
    #     current_key = get_action_key(frames[0])

    #     for i in range(1, len(frames)):
    #         if get_action_key(frames[i]) != current_key:
    #             seg_start = frames[current_start_idx]["frame_id"]
    #             seg_end = frames[i - 1]["frame_id"]
    #             dur = seg_end - seg_start + 1
    #             for j in range(current_start_idx, i):
    #                 f = frames[j].copy()
    #                 f.update({
    #                     "action_segment_start": seg_start,
    #                     "action_segment_end": seg_end,
    #                     "segment_duration": dur
    #                 })
    #                 processed.append(f)
    #             current_key = get_action_key(frames[i])
    #             current_start_idx = i

    #     seg_start = frames[current_start_idx]["frame_id"]
    #     seg_end = frames[-1]["frame_id"]
    #     dur = seg_end - seg_start + 1
    #     for j in range(current_start_idx, len(frames)):
    #         f = frames[j].copy()
    #         f.update({
    #             "action_segment_start": seg_start,
    #             "action_segment_end": seg_end,
    #             "segment_duration": dur
    #         })
    #         processed.append(f)
    #     return processed

    # def _assign_subtasks_to_idle_segments(
    #     self,
    #     all_frames: List[Dict],
    #     active_segments: List[Dict],
    #     active_subtasks: List[str]
    # ) -> None:
    #     if not active_segments:
    #         for f in all_frames:
    #             f["subtask"] = "idle"
    #         return

    #     active_midpoints = [
    #         ((s["action_segment_start"] + s["action_segment_end"]) // 2, subtask)
    #         for s, subtask in zip(active_segments, active_subtasks)
    #     ]

    #     for f in all_frames:
    #         if self._is_idle_segment(f):
    #             mid = (f["action_segment_start"] + f["action_segment_end"]) // 2
    #             nearest = min(active_midpoints, key=lambda x: abs(x[0] - mid))
    #             f["subtask"] = nearest[1]


    def _build_prompt_stage1(self, raw_annotations: List[Dict], has_trajectory: bool, context: str = "") -> str:
        prompt = (
            "You are an expert in robotic task analysis. "
            "Your task is to infer the HIGH-LEVEL SUBTASK (i.e., the GOAL or PURPOSE) for the vedio(input by frames). "
            "A subtask is an initial decomposition of the overall goal. It should be more fine-grained than the overall goal, yet more abstract than basic movements."
            "The granularity of subtasks should be consistent."
            "**All subtasks MUST strictly align with the overall task goal.**\n\n"
        )

        if context.strip():
            prompt += f"The overall goal of the task is: {context}\n\n"
        
        total_images = len(raw_annotations) + (1 if has_trajectory else 0)
        # prompt += f"There are {total_images} input images in total:\n"
        
        if has_trajectory:
            prompt += f"- Image {total_images}: Global motion trajectories of both arms over the entire task\n\n"
        # else:
        #     prompt += "\n"

        prompt += "Per-frame image and arm actions (low-level, DO NOT copy these!):\n"
        for i,ann in enumerate(raw_annotations):
            frame_id = ann["frame"]
            left_desc = ann.get("left_arm_discription", "No action.")
            right_desc = ann.get("right_arm_discription", "No action.")
            prompt += (
                f"Frame {frame_id}:\n"
                f"- Frame image: image {i+1}\n"
                f"- Left arm action: {left_desc}\n"
                f"- Right description: {right_desc}\n\n"
            )

        prompt += (
            "### INSTRUCTIONS:\n"
            "1. **NEVER** output low-level motions (e.g., 'reach', 'grasp', 'move', 'idle', 'adjust').\n"
            "2. Describe WHAT is being achieved: e.g., 'Pick up cup', 'Place box on shelf'.\n"
            "3. For bimanual cooperation, output ONE unified goal (e.g., 'Insert peg into hole').\n"
            "4. Use the GLOBAL TRAJECTORY IMAGE (if provided) to understand the full task flow and ensure consistency.\n"
            "5. Keep phrases imperative, active voice.\n"

            
            '### VERY IMPORTANT:\n'
            'Based on the video and the overall task goal, identify how many objects are manipulated in total, and ensure that the output subtasks collectively involve exactly those objects.\n'
            "**The task proceeds OBJECT-BY-OBJECT. Each object must undergo a complete, closed-loop sequence"
            "(especially: pickup → place/stack/hold...) before any action on a new object begins.\n"
            "Ensure subtasks for the same object are contiguous and form a logical progression.\n "


            "### OUTPUT FORMAT:\n"
            "Return ONLY a JSON list of strings. NOTHING ELSE. NO EXPLANATIONS.\n"
            "Example: [\"Pick up red cup\", \"Pour water into cup\", \"Place cup on table\"]\n"
        )
        return prompt
    
    # def _build_prompt_stage2(
    #     self,
    #     segments: List[Dict],
    #     raw_annotations: List[Dict],
    #     has_trajectory: bool,
    #     subtask_sequence: List[str],
    #     context: str = ""
    # ) -> str:
    #     prompt = ("You are an expert in robotic task segmentation.\n\n"
    #     "Your job is to map each input segment to a high-level subtask.\n\n"
    #     )
    #     if context.strip():
    #         prompt += f"The overall goal of the task is:: {context}\n\n"

    #     # total_images = 2 * len(segments)
    #     # prompt += f"There are {total_images} input images in total:\n"
    #     # for i , seg in enumerate(segments):
    #     #     prompt += f"- Image {2*i+1}: start of Segment {i+1}, frame {seg['action_segment_start']}\n"
    #     #     prompt += f"- Image {2*i+2}: end of Segment {i+1}, frame {seg['action_segment_end']}\n"
    #     # if has_trajectory:
    #     #     prompt += f"- Image {total_images}: Global motion trajectories of both arms over the entire task\n\n"
        
    #     prompt += "Per-segment motion descriptions:\n"
    #     for idx, seg in enumerate(segments, start=1):
    #         prompt += (
    #             f"Segment {idx}:\n"
    #             f"-start frame image: Image {2*idx-1}\n"
    #             f"-end frame image: Image {2*idx-2}\n"
    #             f"- Left arm action: {seg.get('left_arm_discription', 'No action.')}\n"
    #             f"- Right arm action: {seg.get('right_arm_discription', 'No action.')}\n\n"
    #         )
    #     prompt += "You are given the following HIGH-LEVEL SUBTASK SEQUENCE (in order):\n"
    #     for i, sub in enumerate(subtask_sequence, 1):
    #         prompt += f"{i}. {sub}\n"
    #     prompt += "\n"

    #     prompt += (
    #         f"### INSTRUCTIONS:\n"
    #         f"1. Assign a subtask from the provided sequence to each of the {len(segments)} segments.\n"
    #         # f"2. Assignment must follow the temporal order of the subtask sequence — you may stay on the same subtask or move forward, but NEVER go backward.\n"
    #         "2.Assign subtasks by considering the entire task globally: follow the given subtask sequence strictly, "
    #         "ensure every subtask in the sequence is assigned to **at least one segment.**"
    #         f"3. Every subtask in the provided sequence must be assigned to at least one segment—no subtask may be skipped or omitted (especially the last one)."
    #         f"4. **CRITICAL**: A single high-level subtask can span multiple consecutive segments if the action is continuous and intentional. Do not assign a new subtask unless there is a clear change in intention or action.\n"
    #         "5. Semantic Matching Priority: When assigning a subtask to a segment, prioritize matching based on semantic similarity between the subtask name and the action description.\n"
    #         "7. Special handling for gripper actions: Any segment that explicitly describes a gripper closing (e.g., 'Grasp', 'Close gripper', 'Grab') or opening (e.g., 'Release', 'Open gripper', 'Let go') "
    #         "must be assigned a subtask that semantically contains 'grab', 'pick up', 'hold', 'release', 'let go', or similar 'grasping or releasing' intent. Subtasks lacking such semantics (e.g., 'Lift', 'Position', 'Move') are strictly prohibited for these segments.**"
    #         f"### OUTPUT FORMAT:\n"
    #         f"Return ONLY a JSON list of {len(segments)} strings"
    #         # f"Example: [\"Pick up red cup\", \"Pick up red cup\",\"Pour water\", \"Pour water\",\"Place cup down\"]\n"
    #         "check before output: The output must include every subtask from the provided subtask sequence at least once—in the exact order given. No subtask may be omitted, merged, or skipped."
    #     )
            
    #     return prompt

    def _build_prompt_stage2(
        self,
        raw_annotations: List[Dict],
        has_trajectory: bool,
        subtask_sequence: List[str],
        context: str = ""
    ) -> str:
        prompt = "You are an expert in robotic task segmentation.\n\n"

        if context.strip():
            prompt += f"Overall task context: {context}\n\n"

        total_images = len(raw_annotations) + (1 if has_trajectory else 0)
        prompt += f"There are {total_images} input images in total:\n"
        for i, ann in enumerate(raw_annotations):
            prompt += f"- Image {i + 1}: Frame {ann['frame']}\n"
        if has_trajectory:
            prompt += f"- Image {total_images}: Global motion trajectories of both arms over the entire task\n\n"
        else:
            prompt += "\n"

        prompt += "You are given the following HIGH-LEVEL SUBTASK SEQUENCE (in temporal order):\n"
        for i, sub in enumerate(subtask_sequence, 1):
            prompt += f"{i}. {sub}\n"
        prompt += "\n"

        prompt += "Per-frame low-level arm actions :\n"
        for ann in raw_annotations:
            fid = ann["frame"]
            left_desc = ann.get("left_arm_discription", "No action.")
            right_desc = ann.get("right_arm_discription", "No action.")
            prompt += f"- Frame {fid}: Left: {left_desc}; Right: {right_desc}\n"

        prompt += (
            "\n### INSTRUCTIONS:\n"
            "1. Partition the entire video into contiguous segments, each corresponding to ONE subtask from the sequence.\n"
            "2. The segments must be in the SAME ORDER as the subtask sequence (no skipping, no reordering, no going back).\n"
            "3. Every frame must belong to exactly one segment.\n"
            "4. **DO NOT invent new subtasks — only use those in the provided sequence.**\n\n"
            "### OUTPUT FORMAT:\n"
            "Return ONLY a JSON list of objects with keys \"subtask\" and \"frame\".\n"
            "The \"frame\" value is a two-element list [start_frame, end_frame] (inclusive).\n"
            "Example: [{\"subtask\": \"Pick up red cup\", \"frame\": [1, 30]}, {\"subtask\": \"Pour water\", \"frame\": [31, 75]}]\n"
            "Ensure the frame ranges are contiguous and cover all input frames with no gaps or overlaps.\n"
            "Return NOTHING ELSE — no explanations, no markdown, no extra text.\n"
        )
        return prompt
    
    def generate_subtask_sequence(
        self,
        raw_annotations: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> List[str]:
        """
        Stage 1: Generate logical high-level subtask sequence (not per-frame).
        """
        if not raw_annotations:
            return []

        raw_annotations = sorted(raw_annotations, key=lambda x: int(x["frame"]))
        final_context = context if context is not None else self.default_context
        has_trajectory = self.trajectory_path is not None

        # Collect all frame image paths
        image_paths = []
        for ann in raw_annotations:
            frame_id = int(ann["frame"])
            img_path = self._get_image_path(frame_id)
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Frame image not found: {img_path}")
            image_paths.append(img_path)

        # Append trajectory image if available
        if has_trajectory:
            image_paths.append(self.trajectory_path)

        # Build prompt for subtask sequence generation
        prompt = self._build_prompt_stage1(
            raw_annotations=raw_annotations,
            has_trajectory=has_trajectory,
            context=final_context,
        )
        logging.info(f"Stage 1: Generating subtask sequence using {len(image_paths)} images "
                     f"(trajectory={'YES' if has_trajectory else 'NO'})")

        response = self.qwen_client.annotate_clip(image_paths=image_paths, prompt=prompt)
        logging.info(f"Stage 1: Raw response: {response}")
        parsed = safe_parse_json(response, default=[])

        if not isinstance(parsed, list):
            logging.warning("Stage 1 returned non-list response; defaulting to empty list.")
            parsed = []

        # Clean and filter
        cleaned = []
        for s in parsed:
            s_str = str(s).strip()
            if s_str and s_str.lower() not in {"idle", "unknown", "none", "no action", "n/a", "nothing"}:
                cleaned.append(s_str)
        #日志中显示清理前后的子任务
        logging.info(f"Stage 1: Generated subtasks {cleaned}")
        return cleaned

    def align_subtasks_to_frames(
        self,
        raw_annotations: List[Dict[str, Any]],
        subtask_sequence: List[str],
        context: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Stage 2: Assign each frame to the best-matching subtask from the sequence.
        """
        # if not raw_annotations:
        #     return []
        
        # all_frames = self._split_actions(raw_annotations)
        # if not all_frames:
        #     return []

        # segment_dict = {}
        # for f in all_frames:
        #     key = (f["action_segment_start"], f["action_segment_end"])
        #     if key not in segment_dict:
        #         segment_dict[key] = f
        # all_segments = list(segment_dict.values())
        # active_segments = [s for s in all_segments if not self._is_idle_segment(s)]

        # if not active_segments:
        #     self._assign_subtasks_to_idle_segments(all_frames, [], [])
        #     return all_frames
        

        raw_annotations = sorted(raw_annotations, key=lambda x: int(x["frame"]))
        final_context = context if context is not None else self.default_context
        has_trajectory = self.trajectory_path is not None

        # Prepare image paths
        image_paths = [self._get_image_path(int(ann["frame"])) for ann in raw_annotations]
        if not all(os.path.exists(p) for p in image_paths):
            missing = [p for p in image_paths if not os.path.exists(p)]
            raise FileNotFoundError(f"Missing frame images: {missing}")
        # image_paths = []
        # for seg in active_segments:
        #     start_img = self._get_image_path(seg["action_segment_start"])
        #     end_img = self._get_image_path(seg["action_segment_end"])
        #     if not os.path.exists(start_img) or not os.path.exists(end_img):
        #         raise FileNotFoundError(f"Missing images for segment {seg['action_segment_start']}-{seg['action_segment_end']}")
        #     image_paths.extend([start_img, end_img])
        if has_trajectory:
            image_paths.append(self.trajectory_path)

        # Build alignment prompt
        prompt = self._build_prompt_stage2(
            raw_annotations=raw_annotations,
            has_trajectory=has_trajectory,
            subtask_sequence=subtask_sequence,
            context=final_context,
        )

        logging.info(f"Stage 2: Aligning {len(subtask_sequence)} subtasks to {len(raw_annotations)} frames")
        response = self.qwen_client.annotate_clip(image_paths=image_paths, prompt=prompt)
        
        # logging.info(f"Stage 2: active segments num: {len(active_segments)}")
        logging.info(f"Stage 2: Raw alignment response: {response}")
        
        parsed = safe_parse_json(response, default=[])
        # if not isinstance(parsed, list) or len(parsed) != len(active_segments):
        #     raise ValueError(f"Invalid response for batch: expected {len(active_segments)}, got {parsed}")
        # parsed = [str(s).strip() for s in parsed]
       # 验证并回退
        segments = []
        if isinstance(parsed, list) and parsed:
            valid = True
            for seg in parsed:
                if not (isinstance(seg, dict) and "subtask" in seg and "frame" in seg):
                    valid = False
                    break
                if not (isinstance(seg["frame"], list) and len(seg["frame"]) == 2):
                    valid = False
                    break
            if valid:
                segments = parsed
                logging.info(f"Received {len(segments)} subtask segments.")
            else:
                logging.warning("Invalid segment format. Using fallback.")
        else:
            logging.warning("Empty or non-list response. Using fallback segment.")

        if not segments:
            # Fallback: entire task as one segment
            first_frame = int(raw_annotations[0]["frame"])
            last_frame = int(raw_annotations[-1]["frame"])
            segments = [{
                "subtask": final_context or "Complete the stacking task",
                "frame": [first_frame, last_frame]
            }]
        
        logging.info(f"Finished Stage 2 alignment with {len(segments)} segments.")
        # 展开为逐帧
        
        # # Step 4: 回填 active 段
        # active_key_to_subtask = {}
        # for seg, subtask in zip(active_segments, parsed):
        #     key = (seg["action_segment_start"], seg["action_segment_end"])
        #     active_key_to_subtask[key] = subtask
        #     for f in all_frames:
        #         if (f["action_segment_start"], f["action_segment_end"]) == key:
        #             f["subtask"] = subtask
        # # Step 4: 回填 idle 段
        # self._assign_subtasks_to_idle_segments(all_frames, active_segments, parsed)

        # res = convert_to_subtask_sequence(all_frames)

        return expand_subtask_segments_to_frames(segments, raw_annotations)

    def annotate_subtasks(
        self,
        raw_annotations: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Main entry point: two-stage annotation.
        Overrides the one-shot method in parent class.
        """
        if not raw_annotations:
            return []

        # Stage 1: Generate subtask sequence
        subtask_sequence = self.generate_subtask_sequence(raw_annotations, context)
        logging.info(f"Generated subtask sequence: {subtask_sequence}")
        if not subtask_sequence:
            logging.warning("Stage 1 returned empty subtask sequence. Using fallback per-frame annotation.")
            # Fallback to original one-shot method if stage 1 fails completely
            return super().annotate_subtasks(raw_annotations, context)

        # Stage 2: Align frames to subtasks
        aligned_result = self.align_subtasks_to_frames(raw_annotations, subtask_sequence, context)

        return aligned_result