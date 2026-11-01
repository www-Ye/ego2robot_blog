"""Subtask Processor — VLM-based video subtask segmentation.

Uses Qwen3.5 (DashScope API) to split a manipulation video into
semantically meaningful subtasks with start/end frame boundaries.

Only marks subtask boundaries — does NOT cut video or create sub-demos.
The convert script uses subtasks.json to split training_data into episodes.

Input:  input.mp4 (raw video)
Output: subtask_processor/subtasks.json
"""

import os
import json
import logging
import subprocess
import time
import re
import tempfile
import shutil

from ego2robot.processors.base_processor import register_processor

logger = logging.getLogger(__name__)

SUBTASK_PROMPT = """You are watching a first-person manipulation video ({duration:.1f}s).
Task: "{task_desc}"

Segment this video by complete task goals. Each subtask should be an independent, complete objective — not individual action steps.
For example: "Put all fruits into the basket" is ONE subtask. Do NOT split it into "pick up apple" → "place into basket".
If the entire video has only one goal, output just ONE subtask.

Write a SHORT English action instruction (5-12 words) for each subtask.
Subtasks must be contiguous and cover the entire video.

Output ONLY a JSON array:
[{{"description":"Put all fruits into the basket","start_time":0.0,"end_time":30.5}}, ...]"""

SUBTASK_FINE_PROMPT = """You are watching a first-person manipulation video ({duration:.1f}s).
Task: "{task_desc}"

Segment this video into fine-grained action steps. Each subtask should be a single manipulation action (pick, place, push, turn, etc.).
Split whenever the specific action or target object changes.

Write a SHORT English action instruction (5-12 words) for each step.
Subtasks must be contiguous and cover the entire video.

Output ONLY a JSON array:
[{{"description":"Pick up the red cup","start_time":0.0,"end_time":5.2}}, ...]"""


def _get_duration(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps if fps > 0 else 10.0


def _get_fps(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def _get_frame_count(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n if n > 0 else int(_get_duration(video_path) * _get_fps(video_path))


def _cut_video(src, start, end, dst):
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(start), "-to", str(end), "-i", str(src), "-c", "copy", str(dst)],
        capture_output=True, timeout=60,
    )


def _parse_json_safe(text):
    if not text:
        return None
    text = text.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r'\[.*\]', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return None


def _require_remote_vlm(api_key):
    if os.environ.get("EGO2ROBOT_ALLOW_REMOTE_VLM", "0") != "1":
        raise RuntimeError(
            "Remote VLM calls are disabled. The subtask stage sends video and text "
            "to DashScope. Set EGO2ROBOT_ALLOW_REMOTE_VLM=1 to enable it, or "
            "supply local subtask annotations and skip this stage."
        )
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY in the environment for remote VLM calls.")


def _call_vlm_text(prompt, api_key, model):
    """Text-only VLM call via DashScope SDK."""
    _require_remote_vlm(api_key)
    import dashscope
    from dashscope import MultiModalConversation
    dashscope.api_key = api_key
    content = [{"text": prompt}]
    for attempt in range(3):
        try:
            resp = MultiModalConversation.call(
                model=model,
                messages=[{"role": "user", "content": content}],
            )
            if resp.status_code == 200:
                return resp.output.choices[0].message.content[0]["text"]
            if resp.status_code in (429, 500, 502, 503):
                time.sleep(10 * (attempt + 1))
                continue
            break
        except Exception as e:
            logger.error(f"VLM text call exception (attempt {attempt+1}): {e}")
            time.sleep(10 * (attempt + 1))
    return None


def _call_vlm(video_path, prompt, api_key, model):
    _require_remote_vlm(api_key)
    import dashscope
    from dashscope import MultiModalConversation
    dashscope.api_key = api_key

    content = [
        {"video": f"file://{os.path.abspath(video_path)}", "fps": 2.0},
        {"text": prompt},
    ]
    for attempt in range(3):
        try:
            resp = MultiModalConversation.call(
                model=model,
                messages=[{"role": "user", "content": content}],
            )
            if resp.status_code == 200:
                return resp.output.choices[0].message.content[0]["text"]
            if resp.status_code in (429, 500, 502, 503):
                logger.warning(f"VLM rate limit/error {resp.status_code}, retry {attempt+1}")
                time.sleep(10 * (attempt + 1))
                continue
            logger.error(f"VLM error: {resp.status_code}")
            break
        except Exception as e:
            logger.error(f"VLM exception (attempt {attempt+1}): {e}")
            time.sleep(10 * (attempt + 1))
    return None


def vlm_split_subtasks(video_path, task_desc, api_key, model,
                       chunk_sec=40.0, overlap_sec=10.0, prompt_template=None):
    if prompt_template is None:
        prompt_template = SUBTASK_PROMPT
    duration = _get_duration(video_path)
    fps = _get_fps(video_path)
    total_frames = _get_frame_count(video_path)
    step = chunk_sec - overlap_sec

    if duration <= chunk_sec:
        prompt = prompt_template.format(duration=duration, task_desc=task_desc)
        logger.info(f"VLM subtask split (single pass, {duration:.1f}s)")
        resp = _call_vlm(str(video_path), prompt, api_key, model)
        subtasks = _parse_json_safe(resp) if resp else None
        if subtasks:
            for s in subtasks:
                s["start_frame"] = int(s.get("start_time", 0) * fps)
                s["end_frame"] = min(int(s.get("end_time", 0) * fps), total_frames - 1)
                s["skill"] = "vlm_detected"
            return subtasks, fps, total_frames
        return [{"description": task_desc, "skill": "full",
                 "start_frame": 0, "end_frame": total_frames - 1,
                 "start_time": 0, "end_time": duration}], fps, total_frames

    n_chunks = max(1, int((duration - overlap_sec) / step) + 1)
    all_subtasks = []
    prev_subtasks = []
    tmp_dir = tempfile.mkdtemp(prefix="vlm_split_")

    try:
        for i in range(n_chunks):
            t0 = i * step
            t1 = min(t0 + chunk_sec, duration)
            if t1 - t0 < 1:
                break

            seg_path = os.path.join(tmp_dir, f"chunk_{i}.mp4")
            _cut_video(video_path, t0, t1, seg_path)

            prev_ctx = ""
            if prev_subtasks:
                prev_ctx = "\nPreviously: " + "; ".join(
                    s["description"] for s in prev_subtasks[-3:])

            prompt = SUBTASK_PROMPT.format(
                duration=t1 - t0, task_desc=task_desc + prev_ctx)
            logger.info(f"VLM subtask chunk {i+1}/{n_chunks} ({t0:.0f}-{t1:.0f}s)")
            resp = _call_vlm(seg_path, prompt, api_key, model)
            subtasks = _parse_json_safe(resp) if resp else []

            for s in subtasks:
                s["start_time"] = round(s.get("start_time", 0) + t0, 2)
                s["end_time"] = round(s.get("end_time", 0) + t0, 2)
                s["start_frame"] = int(s["start_time"] * fps)
                s["end_frame"] = min(int(s["end_time"] * fps), total_frames - 1)
                s["skill"] = "vlm_detected"

            all_subtasks.extend(subtasks)
            prev_subtasks = all_subtasks.copy()
            time.sleep(3)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_subtasks.sort(key=lambda s: s["start_time"])
    cleaned = []
    for s in all_subtasks:
        if not cleaned:
            cleaned.append(s)
            continue
        if s["start_time"] < cleaned[-1]["end_time"]:
            s["start_time"] = cleaned[-1]["end_time"]
            s["start_frame"] = int(s["start_time"] * fps)
            if s["start_time"] >= s["end_time"]:
                continue
        cleaned.append(s)

    if not cleaned:
        cleaned = [{"description": task_desc, "skill": "full",
                     "start_frame": 0, "end_frame": total_frames - 1,
                     "start_time": 0, "end_time": duration}]
    return cleaned, fps, total_frames


@register_processor("subtask")
class SubtaskProcessor:
    """VLM-based subtask segmentation processor.

    Only outputs subtasks.json with frame boundaries.
    Does NOT cut video or create sub-demo directories.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.vlm_model = cfg.get("vlm_model", "qwen3.5")
        self.vlm_api_key = os.environ.get("DASHSCOPE_API_KEY")
        self.task_description = cfg.get("task_description", "bimanual manipulation task")
        self.chunk_sec = float(cfg.get("vlm_chunk_sec", 40.0))
        self.overlap_sec = float(cfg.get("vlm_overlap_sec", 10.0))
        self.processed_data_root = cfg.get("processed_data_root_dir", ".")
        self.demo_name = cfg.get("demo_name", "")

    @staticmethod
    def check_exists(data_sub_folder, cfg=None):
        root = cfg.get("processed_data_root_dir", ".") if cfg else "."
        demo_name = cfg.get("demo_name", "") if cfg else ""
        save = os.path.join(root, demo_name, str(data_sub_folder), "subtask_processor")
        return os.path.exists(os.path.join(save, "subtasks.json"))

    def process_one_demo(self, data_sub_folder):
        demo_dir = os.path.join(self.processed_data_root, self.demo_name, str(data_sub_folder))
        save_dir = os.path.join(demo_dir, "subtask_processor")
        os.makedirs(save_dir, exist_ok=True)

        video_path = os.path.join(demo_dir, "input.mp4")
        if not os.path.exists(video_path):
            video_path = os.path.join(demo_dir, "video_L.mp4")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"No input video found in {demo_dir}")

        logger.info(f"SubtaskProcessor: splitting {video_path}")
        subtasks, fps, total_frames = vlm_split_subtasks(
            video_path, self.task_description,
            self.vlm_api_key, self.vlm_model,
            self.chunk_sec, self.overlap_sec,
        )

        # Generate diverse description variants for each subtask
        self._augment_descriptions(subtasks)

        output = {
            "video_path": os.path.relpath(video_path, save_dir),
            "fps": fps,
            "total_frames": total_frames,
            "task_description": self.task_description,
            "n_subtasks": len(subtasks),
            "subtasks": subtasks,
        }
        out_path = os.path.join(save_dir, "subtasks.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        logger.info(f"SubtaskProcessor: {len(subtasks)} subtasks -> {out_path}")
        for i, s in enumerate(subtasks):
            logger.info(f"  [{i}] {s.get('start_time',0):.1f}-{s.get('end_time',0):.1f}s "
                        f"(frame {s['start_frame']}-{s['end_frame']}): "
                        f"{s.get('description','')[:60]}")

        # Fine-grained subtask split
        logger.info(f"SubtaskProcessor: fine-grained splitting {video_path}")
        fine_subtasks, _, _ = vlm_split_subtasks(
            video_path, self.task_description,
            self.vlm_api_key, self.vlm_model,
            self.chunk_sec, self.overlap_sec,
            prompt_template=SUBTASK_FINE_PROMPT,
        )
        self._augment_descriptions(fine_subtasks)

        fine_output = {
            "video_path": os.path.relpath(video_path, save_dir),
            "fps": fps,
            "total_frames": total_frames,
            "task_description": self.task_description,
            "n_subtasks": len(fine_subtasks),
            "subtasks": fine_subtasks,
        }
        fine_path = os.path.join(save_dir, "subtasks_fine.json")
        with open(fine_path, "w") as f:
            json.dump(fine_output, f, indent=2, ensure_ascii=False)

        logger.info(f"SubtaskProcessor: {len(fine_subtasks)} fine subtasks -> {fine_path}")

    def _augment_descriptions(self, subtasks):
        """Generate 4 diverse paraphrases for each subtask description."""
        descs = [s["description"] for s in subtasks]
        numbered = "\n".join(f"[{i+1}] {d}" for i, d in enumerate(descs))
        prompt = (
            f"For each numbered action instruction below, write 4 diverse paraphrases. "
            f"Each paraphrase should be 5-12 words, use different verbs and sentence structures. "
            f"Output ONLY JSON: {{\"1\": [\"alt1\", \"alt2\", \"alt3\", \"alt4\"], \"2\": [...]}}\n\n{numbered}"
        )
        try:
            resp = _call_vlm_text(prompt, self.vlm_api_key, self.vlm_model)
            if resp:
                parsed = _parse_json_safe(resp)
                if parsed and isinstance(parsed, dict):
                    for i, s in enumerate(subtasks):
                        key = str(i + 1)
                        if key in parsed and isinstance(parsed[key], list):
                            s["descriptions"] = [s["description"]] + parsed[key][:4]
                            logger.info(f"  [{i}] {len(s['descriptions'])} variants")
        except Exception as e:
            logger.warning(f"Description augmentation failed: {e}")
