"""
Segmentation Processor Plus — SAM3 text-prompted arm segmentation.

Replaces the SAM2 + GroundingDINO + Detectron2 pipeline with a single
SAM3 text-prompt call. No need for bbox stage as prerequisite.

Processing Pipeline:
1. Extract video frames to JPEG folder (SAM3 input format)
2. SAM3 text prompt on the best frame → detect all arms
3. Propagate detections through entire video
4. Merge per-object masks into a single arm mask per frame
5. Temporal post-processing (fill gaps, morphological close)
6. Save masks and visualization (same format as ArmSegmentationProcessor)
"""

import os
import logging
import time
import numpy as np
import cv2
import mediapy as media
from pathlib import Path

from ego2robot.processors.base_processor import BaseProcessor

logger = logging.getLogger(__name__)


class ArmSegmentationProcessorPlus(BaseProcessor):
    """
    SAM3-based arm segmentation processor.

    Uses text prompt to detect and track arms throughout the video.
    Produces the same output format as ArmSegmentationProcessor (masks_arm.npy).
    """

    @staticmethod
    def check_exists(data_sub_folder: str, cfg=None) -> bool:
        root = cfg.get("processed_data_root_dir", ".") if cfg is not None else "."
        demo_name = cfg.get("demo_name", "") if cfg is not None else ""
        save = os.path.join(root, demo_name, str(data_sub_folder), "segmentation_processor")
        return os.path.exists(os.path.join(save, "masks_arm.npy"))

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self._sam3_predictor = None  # lazy init

    def _ensure_sam3(self):
        """Lazy-load SAM3 model on first use."""
        if self._sam3_predictor is not None:
            return
        from sam3.model_builder import build_sam3_video_predictor

        gpu_id = 0  # CUDA_VISIBLE_DEVICES already limits visible GPUs
        logger.info(f"Loading SAM3 on GPU {gpu_id}")

        default_ckpt = os.environ.get("SAM3_CHECKPOINT", "") or str(
            Path(__file__).resolve().parents[2]
            / "third_party" / "sam3" / "checkpoints" / "sam3" / "sam3.pt"
        )
        ckpt_path = self.cfg.get("sam3_checkpoint", default_ckpt)
        if ckpt_path and os.path.exists(ckpt_path):
            print(f"  [SAM3] Loading checkpoint from {ckpt_path}")
            self._sam3_predictor = build_sam3_video_predictor(
                checkpoint_path=ckpt_path, gpus_to_use=[gpu_id],
            )
        else:
            print("  [SAM3] Loading checkpoint from HuggingFace")
            self._sam3_predictor = build_sam3_video_predictor(gpus_to_use=[gpu_id])

    def process_one_demo(self, data_sub_folder: str) -> None:
        save_folder = self.get_save_folder(data_sub_folder)
        paths = self.get_paths(save_folder)

        # Load intrinsics for fps
        K, intrinsics_dict = self._load_camera_intrinsics(paths)
        fps = intrinsics_dict.get("fps", 30)

        # 1. Load video frames
        video_path = self._find_video(save_folder) if not paths.video_left.exists() else str(paths.video_left)
        imgs_rgb = self._load_video(video_path)
        T, H, W = imgs_rgb.shape[:3]
        print(f"  [SAM3 Seg] {T} frames, {W}x{H}")

        # 2. Convert to PIL Image list (SAM3 supports in-memory frames)
        from PIL import Image as PILImage
        pil_frames = [PILImage.fromarray(imgs_rgb[i]) for i in range(T)]

        # 3. Run SAM3 with in-memory frames (avoids JPEG I/O)
        self._ensure_sam3()
        masks = self._run_sam3_arm_segmentation(pil_frames, T, H, W)

        # 4. (no temp cleanup needed — frames were in memory)

        # 5. Visualization: mask regions set to black
        sam_imgs = imgs_rgb.copy()
        for i in range(T):
            sam_imgs[i][masks[i]] = 0

        # 6. Save results (same format as ArmSegmentationProcessor)
        paths.segmentation_processor.mkdir(parents=True, exist_ok=True)
        np.save(str(paths.masks_arm), masks)

        media.write_video(
            str(paths.video_sam_arm),
            sam_imgs,
            fps=fps,
            codec="ffv1",
        )
        media.write_video(
            str(paths.video_masks_arm),
            (masks.astype(np.uint8) * 255)[..., None].repeat(3, axis=-1),
            fps=fps,
            codec="ffv1",
        )
        print(f"  [SAM3 Seg] Saved masks_arm.npy ({T} frames)")

    def _run_sam3_arm_segmentation(self, pil_frames, T: int, H: int, W: int) -> np.ndarray:
        """
        Run SAM3 text-prompted segmentation for arms.

        Long videos are split into overlapping chunks (sam3_chunk_size frames each)
        so peak VRAM stays bounded regardless of video length.  Overlap region masks
        are merged with bitwise-OR so continuity is preserved at chunk boundaries.

        Args:
            pil_frames: list of PIL.Image.Image (in-memory, avoids disk I/O)
            T, H, W: video dimensions

        Returns:
            masks: (T, H, W) bool array
        """
        chunk_size = self.cfg.get("sam3_chunk_size", 400)

        if T <= chunk_size:
            predictor = self._sam3_predictor
            response = predictor.handle_request(dict(
                type="start_session",
                resource_path=pil_frames,
            ))
            session_id = response["session_id"]
            try:
                masks = self._run_sam3_raw_session(predictor, session_id, T, H, W)
            finally:
                predictor.handle_request(dict(type="close_session", session_id=session_id))
        else:
            masks = self._run_sam3_chunked(pil_frames, T, H, W, chunk_size)

        arm_coverage = masks.any(axis=(1, 2)).sum()
        print(f"  [SAM3 Seg] Arms detected in {arm_coverage}/{T} frames (before postproc)")
        masks = self._postprocess_masks(masks)
        arm_coverage_after = masks.any(axis=(1, 2)).sum()
        print(f"  [SAM3 Seg] Arms detected in {arm_coverage_after}/{T} frames (after postproc)")
        return masks

    def _run_sam3_chunked(self, pil_frames, T: int, H: int, W: int, chunk_size: int) -> np.ndarray:
        """Process a long video in overlapping chunks to cap per-session VRAM usage."""
        overlap = self.cfg.get("sam3_chunk_overlap", 50)
        stride = chunk_size - overlap
        masks = np.zeros((T, H, W), dtype=bool)
        predictor = self._sam3_predictor

        chunk_idx = 0
        cs = 0
        while cs < T:
            ce = min(cs + chunk_size, T)
            chunk_T = ce - cs
            chunk_frames = pil_frames[cs:ce]

            print(f"  [SAM3 Seg] Chunk {chunk_idx}: frames [{cs}, {ce}) ({chunk_T} frames)")

            response = predictor.handle_request(dict(
                type="start_session",
                resource_path=chunk_frames,
            ))
            session_id = response["session_id"]
            try:
                chunk_masks = self._run_sam3_raw_session(predictor, session_id, chunk_T, H, W)
            finally:
                predictor.handle_request(dict(type="close_session", session_id=session_id))

            for j in range(chunk_T):
                gj = cs + j
                if cs > 0 and j < overlap:
                    masks[gj] |= chunk_masks[j]  # overlap: union
                else:
                    masks[gj] = chunk_masks[j]

            chunk_idx += 1
            if ce >= T:
                break  # already covered the full video, no more chunks needed
            cs += stride

        return masks

    def _run_sam3_raw_session(self, predictor, session_id, T: int, H: int, W: int) -> np.ndarray:
        """Run SAM3 on one open session and return raw masks (no postprocessing)."""
        text_prompt = self.cfg.get("sam3_text_prompt", "person")
        print(f"  [SAM3 Seg] Text prompt: \"{text_prompt}\"")

        # Try on middle frame first (hands most likely fully visible)
        prompt_frame = T // 2
        response = predictor.handle_request(dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=prompt_frame,
            text=text_prompt,
        ))
        n_objects = len(response["outputs"].get("out_obj_ids", []))
        print(f"  [SAM3 Seg] Frame {prompt_frame}: detected {n_objects} arm instances")

        # Fallback: try other frames if nothing detected
        if n_objects == 0:
            for ff in [0, T // 4, 3 * T // 4, T - 1]:
                response = predictor.handle_request(dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=ff,
                    text=text_prompt,
                ))
                n_objects = len(response["outputs"].get("out_obj_ids", []))
                print(f"  [SAM3 Seg] Fallback frame {ff}: detected {n_objects} arm instances")
                if n_objects > 0:
                    break

        if n_objects == 0:
            print("  [SAM3 Seg] WARNING: No arms detected on any frame")

        masks = np.zeros((T, H, W), dtype=bool)

        for response in predictor.handle_stream_request(dict(
            type="propagate_in_video",
            session_id=session_id,
        )):
            frame_idx = response["frame_index"]
            outputs = response["outputs"]

            if "out_binary_masks" in outputs and outputs["out_binary_masks"] is not None:
                obj_masks = outputs["out_binary_masks"]
                n_pixels = obj_masks.numel() if hasattr(obj_masks, 'numel') else obj_masks.size
                if n_pixels > 0:
                    if hasattr(obj_masks, 'cpu'):
                        merged = obj_masks.any(dim=0).cpu().numpy()
                    else:
                        merged = obj_masks.any(axis=0)
                    if merged.shape != (H, W):
                        merged = cv2.resize(
                            merged.astype(np.uint8), (W, H),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    masks[frame_idx] = merged

        return masks

    def _postprocess_masks(self, masks: np.ndarray) -> np.ndarray:
        """
        Temporal and spatial post-processing.

        1. Fill short temporal gaps (≤3 completely empty frames)
        2. Fix area drops: if a frame's mask area < 50% of local median, replace with neighbor
        3. Morphological close to fill small holes
        """
        T, H, W = masks.shape

        # 1. Fill short temporal gaps (completely empty frames)
        has_mask = masks.any(axis=(1, 2))
        gap_limit = 3
        i = 0
        while i < T:
            if not has_mask[i]:
                j = i
                while j < T and not has_mask[j]:
                    j += 1
                if j - i <= gap_limit and i > 0 and j < T:
                    fill_mask = masks[i - 1] | masks[j]
                    for k in range(i, j):
                        masks[k] = fill_mask
                i = j
            else:
                i += 1

        # 2. Fix area drops: replace frames with suspiciously small masks
        areas = masks.sum(axis=(1, 2)).astype(float)  # (T,)
        if areas.max() > 0:
            # Use a sliding window median (window=11) as reference
            window = 11
            half_w = window // 2
            for i in range(T):
                if areas[i] == 0:
                    continue
                lo = max(0, i - half_w)
                hi = min(T, i + half_w + 1)
                local_areas = areas[lo:hi]
                local_areas_nonzero = local_areas[local_areas > 0]
                if len(local_areas_nonzero) < 3:
                    continue
                local_median = np.median(local_areas_nonzero)
                if areas[i] < local_median * 0.5:
                    # This frame's mask is suspiciously small — replace with nearest good neighbor
                    best_neighbor = None
                    for offset in range(1, half_w + 1):
                        for ni in [i - offset, i + offset]:
                            if 0 <= ni < T and areas[ni] >= local_median * 0.7:
                                best_neighbor = ni
                                break
                        if best_neighbor is not None:
                            break
                    if best_neighbor is not None:
                        masks[i] = masks[best_neighbor]

        # 3. Morphological close per frame
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for i in range(T):
            if masks[i].any():
                masks[i] = cv2.morphologyEx(
                    masks[i].astype(np.uint8), cv2.MORPH_CLOSE, kernel
                ).astype(bool)

        return masks

    @staticmethod
    def _find_video(demo_dir):
        """Find the first video file in demo_dir."""
        demo_dir = str(demo_dir)
        for name in ["video_left.mp4", "video_L.mp4", "video_rgb_imgs.mkv", "input.mp4", "input.mkv"]:
            p = os.path.join(demo_dir, name)
            if os.path.exists(p):
                return p
        for f in sorted(os.listdir(demo_dir)):
            if f.endswith((".mp4", ".mkv", ".avi")) and not f.startswith("video_annot"):
                return os.path.join(demo_dir, f)
        raise FileNotFoundError(f"No video found in {demo_dir}")

    def _load_video(self, video_path) -> np.ndarray:
        """Load video as RGB numpy array.

        Uses pyav (libavformat direct) with cv2.VideoCapture fallback + retry.
        pyav doesn't share cv2's global codec pool, so 64 concurrent SAM3
        workers decoding mpeg4 no longer exhaust the shared libav resource.
        If pyav itself fails we still retry-with-backoff on cv2 before giving up.
        """
        video_path = str(video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # --- primary path: pyav (preferred) ---
        try:
            import av
            container = av.open(video_path)
            try:
                frames = []
                for frame in container.decode(video=0):
                    img = frame.to_ndarray(format="rgb24")
                    frames.append(img)
                if frames:
                    return np.array(frames)
            finally:
                container.close()
        except Exception as e:
            logger.warning(f"[_load_video] pyav failed for {video_path}: {e}. "
                           f"Falling back to cv2.VideoCapture with retry.")

        # --- fallback: cv2.VideoCapture with up to 5 retries (backoff on EAGAIN) ---
        import random
        last_err = None
        for attempt in range(5):
            try:
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    last_err = IOError(f"cv2 could not open {video_path} (attempt {attempt+1})")
                    cap.release()
                    time.sleep(random.uniform(0.5, 2.0))
                    continue
                frames = []
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cap.release()
                if frames:
                    return np.array(frames)
                last_err = IOError(f"cv2 opened but read 0 frames from {video_path}")
            except Exception as e:
                last_err = e
            time.sleep(random.uniform(0.5, 2.0))

        raise IOError(f"Failed to load video after pyav + 5 cv2 retries: {video_path} "
                      f"(last error: {last_err})")

    def close(self):
        """Shutdown SAM3 predictor and clean up autocast context."""
        if self._sam3_predictor is not None:
            # SAM3's Sam3TrackerPredictor enters a bf16 autocast context in
            # __init__ that never exits (by design). We must exit it manually,
            # otherwise subsequent processors (e.g. ProPainter fp16) will fail
            # with "Unexpected floating ScalarType in at::autocast::prioritize".
            #
            # Hierarchy: predictor.model.tracker.bf16_context
            import torch
            model = getattr(self._sam3_predictor, 'model', None)
            if model is not None:
                tracker = getattr(model, 'tracker', None)
                if tracker is not None:
                    bf16_ctx = getattr(tracker, 'bf16_context', None)
                    if bf16_ctx is not None:
                        try:
                            bf16_ctx.__exit__(None, None, None)
                            print("  [SAM3] Exited bf16 autocast context")
                        except Exception:
                            pass
            self._sam3_predictor.shutdown()
            self._sam3_predictor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
