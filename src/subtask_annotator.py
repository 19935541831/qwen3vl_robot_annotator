# src/subtask_annotator.py

import os
import json
import logging
from typing import List, Dict, Any, Optional
from src.postprocessor import safe_parse_json,convert_to_subtask_sequence
from src.qwen3vl_client import Qwen3VLClient
import random
class SubtaskAnnotator:
    def __init__(
        self,
        qwen_client: Qwen3VLClient,
        image_dir: str,
        instruction_path: Optional[str] = None,
        frame_prefix: str = "frame_",
        image_ext: str = ".jpg",
        max_segments_per_call: int = 99999  # 最大段数/次调用
    ):
        self.qwen_client = qwen_client
        self.image_dir = image_dir
        self.frame_prefix = frame_prefix
        self.image_ext = image_ext
        self.max_segments_per_call = max_segments_per_call
        
        self.default_context = ""

        if instruction_path and os.path.exists(instruction_path):
            try:
                with open(instruction_path, 'r', encoding='utf-8') as f:
                    example_data = json.load(f)
                if example_data.get("seen") and isinstance(example_data["seen"], list):
                    self.default_context = example_data["seen"][0]
                    logging.info(f"Loaded default context: {self.default_context[:80]}...")
            except Exception as e:
                logging.error(f"Failed to load example file: {e}")

    def _get_image_path(self, frame_id: int) -> str:
        return os.path.join(self.image_dir, f"{self.frame_prefix}{frame_id:05d}{self.image_ext}")

    def _is_idle_segment(self, seg: Dict[str, Any]) -> bool:
        return seg["left_arm"][0] == "idle" and seg["right_arm"][0] == "idle"

    def _split_actions(self, raw_annotations: list) -> list:
        """按连续动作分段，兼容原始 JSON"""
        if not raw_annotations:
            return []
        frames = [{"frame_id": int(item["frame"]), **item} for item in raw_annotations]
        frames.sort(key=lambda x: x["frame_id"])

        def get_action_key(f):
            return (f["left_arm"][0], f["right_arm"][0])

        processed = []
        current_start_idx = 0
        current_key = get_action_key(frames[0])

        for i in range(1, len(frames)):
            if get_action_key(frames[i]) != current_key:
                seg_start = frames[current_start_idx]["frame_id"]
                seg_end = frames[i - 1]["frame_id"]
                dur = seg_end - seg_start + 1
                for j in range(current_start_idx, i):
                    f = frames[j].copy()
                    f.update({
                        "action_segment_start": seg_start,
                        "action_segment_end": seg_end,
                        "segment_duration": dur
                    })
                    processed.append(f)
                current_key = get_action_key(frames[i])
                current_start_idx = i

        seg_start = frames[current_start_idx]["frame_id"]
        seg_end = frames[-1]["frame_id"]
        dur = seg_end - seg_start + 1
        for j in range(current_start_idx, len(frames)):
            f = frames[j].copy()
            f.update({
                "action_segment_start": seg_start,
                "action_segment_end": seg_end,
                "segment_duration": dur
            })
            processed.append(f)
        return processed

    def _build_global_prompt(self, segments: List[Dict], image_count: int, context: str = "") -> str:
        prompt = (
            "You are an expert in robotic task analysis. "
            "Your task is to infer the HIGH-LEVEL SUBTASK (i.e., the GOAL or PURPOSE) for each motion segment. "
            "**All subtasks MUST strictly align with the overall task context and goal.** "
            "Focus ONLY on the intent that advances the overall task — NEVER describe low-level motions.\n\n"
        )

        if context.strip():
            prompt += f"Overall task context: {context}\n\n"

        prompt += f"There are {len(segments)} motion segments and {image_count} images (in order):\n"
        for i in range(len(segments)):
            prompt += f"- Image {2*i+1}: start of Segment {i+1}\n"
            prompt += f"- Image {2*i+2}: end of Segment {i+1}\n"
        prompt += "\n"
        
        # 新增：说明最后一张图是全局双臂轨迹图
        prompt += f"- Image {image_count}: motion trajectories of the left and right arms over the entire task\n\n"
        prompt += "Per-segment motion descriptions:\n"
        for idx, seg in enumerate(segments, start=1):
            prompt += (
                f"Segment {idx}:\n"
                f"- Frames: {seg['action_segment_start']}–{seg['action_segment_end']} "
                f"({seg['segment_duration']} frames)\n"
                f"- Left arm: {seg.get('left_arm_discription', 'No action.')}\n"
                f"- Right arm: {seg.get('right_arm_discription', 'No action.')}\n\n"
            )

        prompt += (
            "### STRICT OUTPUT RULES:\n"
            "1. **NO atomic or low-level actions**: NEVER output motor commands or joint-level descriptions like:\n"
            "   - 'move gripper', 'open hand', 'rotate wrist', 'reach to X', 'adjust posture', 'idle', etc.\n"
            "   - Instead, describe the **purpose**: e.g., 'Pick up cup', 'Place shoe in box'.\n"
            "2. **High-level only**: Focus on WHAT is being achieved, not HOW.\n"
            "3. **No idle/irrelevant actions**: If a segment doesn’t clearly advance the task, REPEAT the last valid subtask.\n"
            "4. **Bimanual = single goal**: If both arms cooperate, describe ONE unified action (e.g., 'Insert peg into hole').\n"
            "5. **Different hand goals?** Only if truly independent — then output: 'Left: ..., Right: ...' (rare).\n"
            "6. **Multiple objects**:\n"
            "   - If context implies ORDER (e.g., 'arrange three cups left to right'), use 'first/second/third'.\n"
            "   - **Each object’s manipulation must be a complete, closed-loop, and logically coherent action** (e.g., 'Pick up and place cup on shelf', not just 'Pick up cup').\n"
            "   - Sequential manipulation typically means: COMPLETE handling of one object BEFORE starting the next.\n"
            "   - Otherwise, group (e.g., 'Place all blocks on tray').\n"
            
            "7. **Be consistent**: Minimize distinct phrases. Prefer repetition over paraphrasing.\n"
            "8. **Phrase format**: Use the structure: [ACTION] + [OBJECT] + [DESTINATION OBJECT if applicable].\n"
            "   - Examples: 'Place cup on shelf', 'Insert peg into hole', 'Move box to tray'.\n"
            "   - Avoid passive voice, adverbs, or vague terms (e.g., 'carefully', 'the robot').\n"
            "9. **Length**: Keep phrases concise (3–8 words).\n"
            f"10. **Output exactly {len(segments)} phrases — one per segment**.\n\n"
            "### FORMAT:\n"
            "Return ONLY a valid JSON list of strings. NOTHING ELSE. NO EXPLANATIONS.\n"
        )
        return prompt
    
    def _build_prompt(self, raw_annotations: List[Dict], segments: List[Dict], has_trajectory: bool, context: str = "") -> str:
        prompt = (
            "You are an expert in robotic task analysis. "
            "Your task is to infer the HIGH-LEVEL SUBTASK (i.e., the GOAL or PURPOSE) for each video frame. "
            "**All subtasks MUST strictly align with the overall task context and goal.**\n\n"
        )

        if context.strip():
            prompt += f"Overall task context: {context}\n\n"

        total_images = 2 * len(segments) + (1 if has_trajectory else 0)
        prompt += f"There are {total_images} input images in total:\n"
        for i , seg in enumerate(segments):
            prompt += f"- Image {2*i+1}: start of Segment {i+1}, frame {seg['action_segment_start']}\n"
            prompt += f"- Image {2*i+2}: end of Segment {i+1}, frame {seg['action_segment_end']}\n"
        prompt += "\n"
        if has_trajectory:
            prompt += f"- Image {total_images}: Global motion trajectories of both arms over the entire task\n\n"
        else:
            prompt += "\n"

        prompt += "Per-frame arm actions (low-level, DO NOT copy these!):\n"
        for ann in raw_annotations:
            frame_id = ann["frame"]
            left = ann.get("left_arm", ["idle"])[0]
            right = ann.get("right_arm", ["idle"])[0]
            left_desc = ann.get("left_arm_discription", "No action.")
            right_desc = ann.get("right_arm_discription", "No action.")
            prompt += (
                f"Frame {frame_id}:\n"
                f"- Left arm action: {left}\n"
                f"- Left description: {left_desc}\n"
                f"- Right arm action: {right}\n"
                f"- Right description: {right_desc}\n\n"
            )

        prompt += (
            "### INSTRUCTIONS:\n"
            "1. For EACH frame above, assign ONE high-level subtask that reflects the ROBOT'S INTENT.\n"
            "2. **NEVER** output low-level motions (e.g., 'reach', 'grasp', 'move', 'idle', 'adjust').\n"
            "3. Describe WHAT is being achieved: e.g., 'Pick up cup', 'Place box on shelf'.\n"
            "4. If the robot is idle or performing non-goal actions, REPEAT the last meaningful subtask.\n"
            "5. For bimanual cooperation, output ONE unified goal (e.g., 'Insert peg into hole').\n"
            "6. Use the GLOBAL TRAJECTORY IMAGE (if provided) to understand the full task flow and ensure consistency.\n"
            "7. Keep phrases concise (3–8 words), imperative, active voice: [ACTION] [OBJECT] [LOCATION].\n"
            "8. **Output exactly one subtask per input frame, in the same order.**\n\n"
            "### OUTPUT FORMAT:\n"
            "Return ONLY a JSON list of strings. NOTHING ELSE. NO EXPLANATIONS.\n"
            f"List length MUST be exactly {len(segments)}.\n"
        )
        return prompt

    def _consolidate_subtasks_prompt(
        self,
        raw_subtasks: List[str],
        context: str = ""
    ) -> str:
        context_line = f"Overall task: {context}" if context.strip() else "Overall task: Not specified."

        return f"""
    You are an expert in task abstraction. Consolidate the input subtasks into HIGH-LEVEL, SEMANTICALLY CONSISTENT phrases — **without changing the number of subtasks**.

    ### CORE RULES:
    1.**Task alignment**: Every subtask MUST be consistent with the overall task goal. Discard or reinterpret any input phrase that implies off-task behavior.
    2. **NO atomic actions**: Eliminate any low-level motor descriptions (e.g., 'move gripper', 'close hand', 'reach', 'adjust arm'). 
    3. **Preserve length**: Output list MUST have exactly {len(raw_subtasks)} items.
    4. **Consolidate sequences**: Replace consecutive low-level steps that form one logical action with an identical high-level phrase (e.g., ["Move to cup", "Grasp cup"] → ["Pick up cup", "Pick up cup"]).
    5. **Maximize repetition**: Use the SAME phrase for all steps belonging to one logical subtask.
    6. **Preserve meaning**: Never alter task intent, object identity, or sequence logic.
    7. **Bimanual consistency**: If arms cooperate on same object(s), use ONE unified phrase for all related segments (e.g., "Place both shoes in box").
    8. **Ordered multi-object handling**:
        - if context implies sequence (e.g., 'arrange three cups left to right'), use 'first/second/third'.
        - Sequential handling means: one object is fully processed before the next begins.
        - **Each object must be manipulated via a complete, closed-loop action** (e.g., from grasp to final placement). Do not split a single object’s handling across multiple subtasks unless the input explicitly shows distinct logical phases.
        - DO NOT infer order from interleaved or partial actions.
        - DO NOT collapse distinct ordinal actions (e.g., keep "Place first cup", "Place second cup" separate).
        - If no ordering, group (e.g., "Place all cups on shelf").
    7. **Independent hand actions?** Only if truly separate goals — then use: "Left: X, Right: Y". (This is rare.)

    ### CONTEXT:
    {context_line}
    **All output must directly serve this goal.**

    ### INPUT SUBTASKS:
    {json.dumps(raw_subtasks, ensure_ascii=False)}

    ### OUTPUT REQUIREMENTS:
    - Return ONLY a JSON array of strings.
    - Each string: 3–8 word imperative phrase (e.g., "Insert battery into slot").
    - **Each phrase MUST follow the format: [ACTION] + [OBJECT] + [DIRECTION/LOCATION if applicable].**
        - ✅ Good: "Place first cup on shelf", "Insert battery into compartment"
        - ❌ Bad: "Grasping cup", "The cup was moved", "Move object"
    - NO extra text, comments, or formatting.
    - Array length = {len(raw_subtasks)}.

    ### EXAMPLES:
    Input: ["Move to cup", "Grasp cup", "Lift cup"] → Output: ["Pick up cup", "Pick up cup", "Pick up cup"]
    Input: ["Place left shoe", "Place right shoe"] → Output: ["Place both shoes in box", "Place both shoes in box"]
    Input: ["Pick up red cup", "Pick up blue cup"] (context: "Arrange cups left to right") → Output: ["Place first cup on shelf", "Place second cup on shelf"]

    Now consolidate the input subtasks accordingly.
    """
    
    def _assign_subtasks_to_idle_segments(
        self,
        all_frames: List[Dict],
        active_segments: List[Dict],
        active_subtasks: List[str]
    ) -> None:
        if not active_segments:
            for f in all_frames:
                f["subtask"] = "idle"
            return

        active_midpoints = [
            ((s["action_segment_start"] + s["action_segment_end"]) // 2, subtask)
            for s, subtask in zip(active_segments, active_subtasks)
        ]

        for f in all_frames:
            if self._is_idle_segment(f):
                mid = (f["action_segment_start"] + f["action_segment_end"]) // 2
                nearest = min(active_midpoints, key=lambda x: abs(x[0] - mid))
                f["subtask"] = nearest[1]

    def _process_segment_batch(self, segments: List[Dict], context: str) -> List[str]:
        """处理一个 batch 的 active segments"""
        image_paths = []
        for seg in segments:
            start_img = self._get_image_path(seg["action_segment_start"])
            end_img = self._get_image_path(seg["action_segment_end"])
            if not os.path.exists(start_img) or not os.path.exists(end_img):
                raise FileNotFoundError(f"Missing images for segment {seg['action_segment_start']}-{seg['action_segment_end']}")
            image_paths.extend([start_img, end_img])

        prompt = self._build_global_prompt(segments, len(image_paths), context=context)
        response = self.qwen_client.annotate_clip(image_paths=image_paths, prompt=prompt)
        parsed = safe_parse_json(response, default=[])
        if not isinstance(parsed, list) or len(parsed) != len(segments):
            raise ValueError(f"Invalid response for batch: expected {len(segments)}, got {parsed}")
        return [str(s).strip() for s in parsed]

    def annotate_subtasks(
        self,
        raw_annotations: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        # Step 1: 分段
        all_frames = self._split_actions(raw_annotations)
        if not all_frames:
            return []

        segment_dict = {}
        for f in all_frames:
            key = (f["action_segment_start"], f["action_segment_end"])
            if key not in segment_dict:
                segment_dict[key] = f
        all_segments = list(segment_dict.values())
        active_segments = [s for s in all_segments if not self._is_idle_segment(s)]

        if not active_segments:
            self._assign_subtasks_to_idle_segments(all_frames, [], [])
            return all_frames

        # Step 2: 分 batch 处理
        final_context = context if context is not None else self.default_context
        all_active_subtasks = []

        for i in range(0, len(active_segments), self.max_segments_per_call):
            batch = active_segments[i:i + self.max_segments_per_call]
            logging.info(f"Processing batch {i//self.max_segments_per_call + 1} with {len(batch)} segments")
            subtasks = self._process_segment_batch(batch, final_context)
            all_active_subtasks.extend(subtasks)
        
        # step 3 整体优化合并
        consolidate_prompt = self._consolidate_subtasks_prompt(
            raw_subtasks=all_active_subtasks,context=final_context
        )
        consolidate_response = self.qwen_client.annotate_clip(prompt=consolidate_prompt)
        consolidated_subtasks = safe_parse_json(consolidate_response, default=all_active_subtasks)
        if not isinstance(consolidated_subtasks, list) or len(consolidated_subtasks) != len(active_segments):
            logging.warning("Consolidation response invalid, using original subtasks.")
            all_consolidate_active_subtasks = consolidated_subtasks
        else:
            all_consolidate_active_subtasks = [str(s).strip() for s in consolidated_subtasks]

        # Step 4: 回填 active 段
        active_key_to_subtask = {}
        for seg, subtask in zip(active_segments, all_consolidate_active_subtasks):
        # for seg, subtask in zip(active_segments, all_active_subtasks):
            key = (seg["action_segment_start"], seg["action_segment_end"])
            active_key_to_subtask[key] = subtask
            for f in all_frames:
                if (f["action_segment_start"], f["action_segment_end"]) == key:
                    f["subtask"] = subtask

        # Step 4: 回填 idle 段
        self._assign_subtasks_to_idle_segments(all_frames, active_segments, all_consolidate_active_subtasks)
        # self._assign_subtasks_to_idle_segments(all_frames, active_segments, all_active_subtasks)
        
        res = convert_to_subtask_sequence(all_frames)

        return res