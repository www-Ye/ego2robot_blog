"""
Hand Inpainting Processor Plus — ProPainter-based video inpainting.

Replaces E2FGVI with ProPainter (ICCV 2023) for higher-quality
temporal-consistent hand removal using:
  1. RAFT bidirectional optical flow estimation
  2. Recurrent flow completion in masked regions
  3. Image propagation via completed flow
  4. Feature propagation + Sparse Transformer refinement

Reference:
  ProPainter: Improving Propagation and Transformer for Video Inpainting
  https://github.com/sczhou/ProPainter
"""

import sys
import cv2
from PIL import Image
import numpy as np
import scipy.ndimage
import os
from pathlib import Path
from tqdm import tqdm
import torch
import mediapy as media
import logging
from typing import List, Tuple, Optional, Any

from ego2robot.processors.base_processor import BaseProcessor

# ProPainter imports — resolved at runtime via sys.path
_PROPAINTER_ROOT = os.environ.get("PROPAINTER_ROOT", "/path/to/ProPainter")
if not os.path.isdir(_PROPAINTER_ROOT):
    _PROPAINTER_ROOT = str(Path(__file__).resolve().parents[2] / "third_party" / "ProPainter")
if _PROPAINTER_ROOT not in sys.path:
    sys.path.insert(0, _PROPAINTER_ROOT)

from model.modules.flow_comp_raft import RAFT_bi            # type: ignore
from model.recurrent_flow_completion import RecurrentFlowCompleteNet  # type: ignore
from model.propainter import InpaintGenerator                # type: ignore
from core.utils import to_tensors                            # type: ignore

# Default weight paths (relative to ProPainter root)
_WEIGHTS = {
    "raft": "weights/raft-things.pth",
    "flow_completion": "weights/recurrent_flow_completion.pth",
    "propainter": "weights/ProPainter.pth",
}

logger = logging.getLogger(__name__)


class HandInpaintProcessorPlus(BaseProcessor):
    """
    ProPainter-based hand inpainting processor.

    Compared to the original E2FGVI-based HandInpaintProcessor:
      - Uses optical-flow propagation for better temporal consistency
      - Supports fp16 inference for lower VRAM usage
      - Handles long videos via sub-video splitting

    Attributes:
        device: GPU/CPU device for inference.
        use_fp16 (bool): Whether to use half-precision inference.
        neighbor_length (int): Number of local neighboring frames.
        ref_stride (int): Stride for global reference frame selection.
        subvideo_length (int): Maximum sub-video length for chunked processing.
        mask_dilation (int): Dilation iterations for flow and inpainting masks.
    """

    @staticmethod
    def check_exists(data_sub_folder: str, cfg=None) -> bool:
        root = cfg.get("processed_data_root_dir", ".") if cfg is not None else "."
        demo_name = cfg.get("demo_name", "") if cfg is not None else ""
        save = os.path.join(root, demo_name, str(data_sub_folder), "inpaint_processor")
        return os.path.exists(os.path.join(save, "video_human_inpaint.mkv"))

    def __init__(self, args: Any) -> None:
        super().__init__(args)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16: bool = getattr(args, "fp16", True) and self.device.type == "cuda"

        # Temporal parameters
        self.neighbor_length: int = getattr(args, "neighbor_length", 10)
        self.ref_stride: int = getattr(args, "ref_stride", 10)
        self.subvideo_length: int = getattr(args, "subvideo_length", 80)

        # Mask dilation
        self.mask_dilation: int = getattr(args, "mask_dilation", 4)

        # Resolution scaling (inherited from original processor)
        self.scale_factor: int = getattr(args, "scale_factor", 2)

        # ---- Load the three ProPainter models ----
        propainter_root = Path(_PROPAINTER_ROOT)

        raft_ckpt = str(propainter_root / _WEIGHTS["raft"])
        self.fix_raft = RAFT_bi(raft_ckpt, self.device)

        flow_ckpt = str(propainter_root / _WEIGHTS["flow_completion"])
        self.fix_flow_complete = RecurrentFlowCompleteNet(flow_ckpt)
        for p in self.fix_flow_complete.parameters():
            p.requires_grad = False
        self.fix_flow_complete.to(self.device)
        self.fix_flow_complete.eval()

        pp_ckpt = str(propainter_root / _WEIGHTS["propainter"])
        self.model = InpaintGenerator(model_path=pp_ckpt).to(self.device)
        self.model.eval()

        logger.info("ProPainter models loaded from %s", propainter_root)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self):
        """Explicitly release ProPainter models and free GPU memory."""
        for attr in ('fix_raft', 'fix_flow_complete', 'model'):
            if hasattr(self, attr):
                delattr(self, attr)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Public API (same interface as HandInpaintProcessor)
    # ------------------------------------------------------------------

    def process_one_demo(self, data_sub_folder: str) -> None:
        save_folder = self.get_save_folder(data_sub_folder)
        paths = self.get_paths(save_folder)
        if not os.path.exists(paths.inpaint_processor):
            os.makedirs(paths.inpaint_processor)

        self._process_frames(paths)
        self._update_video_annot(paths)

    # ------------------------------------------------------------------
    # Internal pipeline
    # ------------------------------------------------------------------

    def _process_frames(self, paths: Any) -> None:
        # Load camera intrinsics for fps
        K, intrinsics_dict = self._load_camera_intrinsics(paths)
        self.fps = intrinsics_dict["fps"]

        # 1. Load frames
        frames_pil, output_size = self._load_and_prepare_frames(paths)
        video_length = len(frames_pil)
        w, h = frames_pil[0].size  # PIL: (w, h)
        logger.info("Processing %d frames at %dx%d", video_length, w, h)

        # 2. Load masks — produce flow_masks and masks_dilated
        flow_masks_pil, masks_dilated_pil = self._read_mask_propainter(
            paths.masks_arm, video_length, (w, h),
            flow_mask_dilates=self.mask_dilation,
            mask_dilates=self.mask_dilation,
        )

        # 3. Convert to tensors  (B=1, T, C, H, W)
        frames_inp = [np.array(f).astype(np.uint8) for f in frames_pil]
        frames_t = to_tensors()(frames_pil).unsqueeze(0) * 2 - 1
        flow_masks_t = to_tensors()(flow_masks_pil).unsqueeze(0)
        masks_dilated_t = to_tensors()(masks_dilated_pil).unsqueeze(0)

        frames_t = frames_t.to(self.device)
        flow_masks_t = flow_masks_t.to(self.device)
        masks_dilated_t = masks_dilated_t.to(self.device)

        # 4. Compute optical flow (always fp32 for RAFT)
        gt_flows_bi = self._compute_optical_flow(frames_t, video_length)

        # 5. Optional fp16
        if self.use_fp16:
            frames_t = frames_t.half()
            flow_masks_t = flow_masks_t.half()
            masks_dilated_t = masks_dilated_t.half()
            gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())
            self.fix_flow_complete = self.fix_flow_complete.half()
            self.model = self.model.half()

        # 6. Complete flow
        pred_flows_bi = self._complete_flow(gt_flows_bi, flow_masks_t)

        # 7. Image propagation
        updated_frames, updated_masks = self._image_propagation(
            frames_t, masks_dilated_t, pred_flows_bi, video_length, h, w,
        )

        # 8. Feature propagation + Transformer → composite
        comp_frames = self._feature_propagation_and_composite(
            updated_frames, updated_masks, masks_dilated_t,
            pred_flows_bi, frames_inp, video_length, h, w,
        )

        # 9. Verify and save
        missing = [i for i, f in enumerate(comp_frames) if f is None]
        if missing:
            raise RuntimeError(f"Unprocessed frames after ProPainter: {missing}")

        # Resize back to the expected output resolution if ProPainter used
        # a different (mod-8) processing resolution
        out_w, out_h = output_size
        if (w, h) != (out_w, out_h):
            logger.info("Resizing output from %dx%d to %dx%d", w, h, out_w, out_h)
            comp_frames = [
                cv2.resize(f.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                for f in comp_frames
            ]

        logger.info("Successfully processed all %d frames", video_length)
        media.write_video(paths.video_human_inpaint, comp_frames, fps=self.fps, codec="ffv1")

        # Save an H.264 mp4 copy for easy preview in VS Code / browsers
        mp4_path = str(paths.video_human_inpaint).replace(".mkv", ".mp4")
        try:
            import subprocess
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(paths.video_human_inpaint),
                 "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-an", mp4_path],
                check=True, capture_output=True,
            )
        except FileNotFoundError:
            pass  # ffmpeg not installed on this machine — skip mp4 copy
        except subprocess.CalledProcessError as e:
            logger.warning(f"[hand_inpaint] ffmpeg conversion failed for {mp4_path}: "
                           f"exit={e.returncode}")

        # restore fp32 models for next demo
        if self.use_fp16:
            self.fix_flow_complete = self.fix_flow_complete.float()
            self.model = self.model.float()

    # ------------------------------------------------------------------
    # Sub-steps
    # ------------------------------------------------------------------

    def _load_and_prepare_frames(self, paths: Any) -> Tuple[List[Image.Image], Tuple[int, int]]:
        frames = [Image.fromarray(f) for f in media.read_video(paths.video_rgb_imgs)]
        h_orig, w_orig = frames[0].height, frames[0].width

        if self.epic or not getattr(self, 'output_resize', True):
            size = (w_orig, h_orig)
        else:
            if self.square:
                out_res = np.array([self.output_resolution, self.output_resolution])
            else:
                out_res = np.array([int(w_orig / h_orig * self.output_resolution), self.output_resolution])
            out_res = out_res.astype(np.int32)
            size = tuple(out_res)
            frames = [f.resize(size) for f in frames]

        # Record the target output size (what downstream processors expect)
        output_size = frames[0].size  # (w, h)

        # Ensure dimensions are multiples of 8 (ProPainter requirement)
        cur_w, cur_h = frames[0].size
        proc_w = cur_w - cur_w % 8
        proc_h = cur_h - cur_h % 8
        if (proc_w, proc_h) != (cur_w, cur_h):
            frames = [f.resize((proc_w, proc_h)) for f in frames]

        return frames, output_size

    @staticmethod
    def _read_mask_propainter(
        mask_path: str,
        length: int,
        size: Tuple[int, int],
        flow_mask_dilates: int = 8,
        mask_dilates: int = 5,
    ) -> Tuple[List[Image.Image], List[Image.Image]]:
        """Load .npy arm masks and produce ProPainter-style flow + dilated masks."""
        raw_masks = np.load(mask_path, allow_pickle=True)

        flow_masks: List[Image.Image] = []
        masks_dilated: List[Image.Image] = []

        for mask_frame in raw_masks:
            mask_img = Image.fromarray(mask_frame)
            mask_img = mask_img.resize(size, Image.NEAREST)
            mask_arr = np.array(mask_img.convert("L"))

            # Flow mask — larger dilation for trustworthy flow
            if flow_mask_dilates > 0:
                flow_arr = scipy.ndimage.binary_dilation(
                    mask_arr, iterations=flow_mask_dilates
                ).astype(np.uint8)
            else:
                flow_arr = (mask_arr > 0).astype(np.uint8)
            flow_masks.append(Image.fromarray(flow_arr * 255))

            # Inpainting mask — moderate dilation
            if mask_dilates > 0:
                dilated_arr = scipy.ndimage.binary_dilation(
                    mask_arr, iterations=mask_dilates
                ).astype(np.uint8)
            else:
                dilated_arr = (mask_arr > 0).astype(np.uint8)
            masks_dilated.append(Image.fromarray(dilated_arr * 255))

        return flow_masks, masks_dilated

    def _compute_optical_flow(self, frames_t: torch.Tensor, video_length: int):
        """Compute bidirectional optical flow using RAFT (always fp32)."""
        width = frames_t.size(-1)
        if width <= 640:
            short_clip_len = 12
        elif width <= 720:
            short_clip_len = 8
        elif width <= 1280:
            short_clip_len = 4
        else:
            short_clip_len = 2

        with torch.no_grad():
            if video_length > short_clip_len:
                gt_flows_f, gt_flows_b = [], []
                for f in range(0, video_length, short_clip_len):
                    end_f = min(video_length, f + short_clip_len)
                    start_f = f if f == 0 else f - 1
                    flows_f, flows_b = self.fix_raft(frames_t[:, start_f:end_f], iters=20)
                    gt_flows_f.append(flows_f)
                    gt_flows_b.append(flows_b)
                    torch.cuda.empty_cache()
                gt_flows_bi = (torch.cat(gt_flows_f, dim=1), torch.cat(gt_flows_b, dim=1))
            else:
                gt_flows_bi = self.fix_raft(frames_t, iters=20)
                torch.cuda.empty_cache()

        return gt_flows_bi

    def _complete_flow(self, gt_flows_bi, flow_masks_t):
        """Complete optical flow in masked regions."""
        flow_length = gt_flows_bi[0].size(1)

        with torch.no_grad():
            if flow_length > self.subvideo_length:
                pred_flows_f, pred_flows_b = [], []
                pad_len = 5
                for f in range(0, flow_length, self.subvideo_length):
                    s_f = max(0, f - pad_len)
                    e_f = min(flow_length, f + self.subvideo_length + pad_len)
                    pad_len_s = max(0, f) - s_f
                    pad_len_e = e_f - min(flow_length, f + self.subvideo_length)

                    sub_flows = (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f])
                    sub_masks = flow_masks_t[:, s_f:e_f + 1]

                    pred_sub, _ = self.fix_flow_complete.forward_bidirect_flow(sub_flows, sub_masks)
                    pred_sub = self.fix_flow_complete.combine_flow(sub_flows, pred_sub, sub_masks)

                    pred_flows_f.append(pred_sub[0][:, pad_len_s:e_f - s_f - pad_len_e])
                    pred_flows_b.append(pred_sub[1][:, pad_len_s:e_f - s_f - pad_len_e])
                    torch.cuda.empty_cache()

                pred_flows_bi = (torch.cat(pred_flows_f, dim=1), torch.cat(pred_flows_b, dim=1))
            else:
                pred_flows_bi, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks_t)
                pred_flows_bi = self.fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks_t)
                torch.cuda.empty_cache()

        return pred_flows_bi

    def _image_propagation(self, frames_t, masks_dilated_t, pred_flows_bi,
                           video_length: int, h: int, w: int):
        """Propagate known pixels using completed flow."""
        masked_frames = frames_t * (1 - masks_dilated_t)
        sub_len = min(100, self.subvideo_length)

        with torch.no_grad():
            if video_length > sub_len:
                updated_frames_list, updated_masks_list = [], []
                pad_len = 10
                for f in range(0, video_length, sub_len):
                    s_f = max(0, f - pad_len)
                    e_f = min(video_length, f + sub_len + pad_len)
                    pad_len_s = max(0, f) - s_f
                    pad_len_e = e_f - min(video_length, f + sub_len)

                    b, t = 1, e_f - s_f
                    sub_flows = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                    prop_imgs, upd_masks = self.model.img_propagation(
                        masked_frames[:, s_f:e_f], sub_flows,
                        masks_dilated_t[:, s_f:e_f], "nearest",
                    )
                    upd_frames = (
                        frames_t[:, s_f:e_f] * (1 - masks_dilated_t[:, s_f:e_f])
                        + prop_imgs.view(b, t, 3, h, w) * masks_dilated_t[:, s_f:e_f]
                    )
                    upd_masks = upd_masks.view(b, t, 1, h, w)

                    updated_frames_list.append(upd_frames[:, pad_len_s:t - pad_len_e])
                    updated_masks_list.append(upd_masks[:, pad_len_s:t - pad_len_e])
                    torch.cuda.empty_cache()

                updated_frames = torch.cat(updated_frames_list, dim=1)
                updated_masks = torch.cat(updated_masks_list, dim=1)
            else:
                b, t = 1, video_length
                prop_imgs, upd_masks = self.model.img_propagation(
                    masked_frames, pred_flows_bi, masks_dilated_t, "nearest",
                )
                updated_frames = (
                    frames_t * (1 - masks_dilated_t)
                    + prop_imgs.view(b, t, 3, h, w) * masks_dilated_t
                )
                updated_masks = upd_masks.view(b, t, 1, h, w)
                torch.cuda.empty_cache()

        return updated_frames, updated_masks

    def _feature_propagation_and_composite(
        self,
        updated_frames, updated_masks, masks_dilated_t,
        pred_flows_bi, ori_frames, video_length: int, h: int, w: int,
    ) -> List[Optional[np.ndarray]]:
        """Feature propagation + Transformer refinement → composite frames."""
        comp_frames: List[Optional[np.ndarray]] = [None] * video_length
        neighbor_stride = self.neighbor_length // 2

        if video_length > self.subvideo_length:
            ref_num = self.subvideo_length // self.ref_stride
        else:
            ref_num = -1

        for f in tqdm(range(0, video_length, neighbor_stride), desc="ProPainter inpainting"):
            neighbor_ids = list(range(
                max(0, f - neighbor_stride),
                min(video_length, f + neighbor_stride + 1),
            ))
            ref_ids = self._get_ref_index(f, neighbor_ids, video_length, self.ref_stride, ref_num)

            selected_imgs = updated_frames[:, neighbor_ids + ref_ids, :, :, :]
            selected_masks = masks_dilated_t[:, neighbor_ids + ref_ids, :, :, :]
            selected_update_masks = updated_masks[:, neighbor_ids + ref_ids, :, :, :]
            selected_pred_flows_bi = (
                pred_flows_bi[0][:, neighbor_ids[:-1], :, :, :],
                pred_flows_bi[1][:, neighbor_ids[:-1], :, :, :],
            )

            with torch.no_grad():
                l_t = len(neighbor_ids)
                pred_img = self.model(
                    selected_imgs, selected_pred_flows_bi,
                    selected_masks, selected_update_masks, l_t,
                )
                pred_img = pred_img.view(-1, 3, h, w)
                pred_img = (pred_img + 1) / 2
                pred_img = pred_img.cpu().permute(0, 2, 3, 1).numpy() * 255

                binary_masks = (
                    masks_dilated_t[0, neighbor_ids, :, :, :]
                    .cpu()
                    .permute(0, 2, 3, 1)
                    .numpy()
                    .astype(np.uint8)
                )

                for i, idx in enumerate(neighbor_ids):
                    img = (
                        pred_img[i].astype(np.uint8) * binary_masks[i]
                        + ori_frames[idx] * (1 - binary_masks[i])
                    )
                    if comp_frames[idx] is None:
                        comp_frames[idx] = img
                    else:
                        comp_frames[idx] = (
                            comp_frames[idx].astype(np.float32) * 0.5
                            + img.astype(np.float32) * 0.5
                        ).astype(np.uint8)

            torch.cuda.empty_cache()

        return comp_frames

    @staticmethod
    def _get_ref_index(
        mid_neighbor_id: int,
        neighbor_ids: List[int],
        length: int,
        ref_stride: int = 10,
        ref_num: int = -1,
    ) -> List[int]:
        """Select global reference frame indices (same logic as ProPainter)."""
        ref_index: List[int] = []
        if ref_num == -1:
            for i in range(0, length, ref_stride):
                if i not in neighbor_ids:
                    ref_index.append(i)
        else:
            start_idx = max(0, mid_neighbor_id - ref_stride * (ref_num // 2))
            end_idx = min(length, mid_neighbor_id + ref_stride * (ref_num // 2))
            for i in range(start_idx, end_idx, ref_stride):
                if i not in neighbor_ids:
                    if len(ref_index) > ref_num:
                        break
                    ref_index.append(i)
        return ref_index

    def _update_video_annot(self, paths) -> None:
        """
        Re-generate video_annot.mp4 with seg and inpaint results in the top row.

        Layout:
            top-left:  arm segmentation overlay (mask regions darkened)
            top-right: hand inpainting result (clean background)
            bottom-left / bottom-right: kept from existing video_annot
        """
        annot_path = str(paths.video_annot)
        if not os.path.exists(annot_path):
            return

        seg_path = str(paths.video_sam_arm)
        inpaint_path = str(paths.video_human_inpaint)

        has_seg = os.path.exists(seg_path)
        has_inpaint = os.path.exists(inpaint_path)
        if not has_seg and not has_inpaint:
            return

        # Read existing annot to get bottom row
        cap_annot = cv2.VideoCapture(annot_path)
        fps = cap_annot.get(cv2.CAP_PROP_FPS) or 30
        total_w = int(cap_annot.get(cv2.CAP_PROP_FRAME_WIDTH))
        total_h = int(cap_annot.get(cv2.CAP_PROP_FRAME_HEIGHT))
        half_w, half_h = total_w // 2, total_h // 2

        cap_seg = cv2.VideoCapture(seg_path) if has_seg else None
        cap_inp = cv2.VideoCapture(inpaint_path) if has_inpaint else None

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        tmp_path = annot_path + ".tmp.mp4"
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (total_w, total_h))

        while True:
            ret, annot_frame = cap_annot.read()
            if not ret:
                break

            # Bottom row: keep from existing annot
            bottom_row = annot_frame[half_h:, :, :]

            # Top-left: seg overlay
            if cap_seg and cap_seg.isOpened():
                ret_s, f_seg = cap_seg.read()
                if ret_s:
                    top_left = cv2.resize(f_seg, (half_w, half_h))
                else:
                    top_left = np.zeros((half_h, half_w, 3), dtype=np.uint8)
            else:
                top_left = annot_frame[:half_h, :half_w, :]

            # Top-right: inpaint result
            if cap_inp and cap_inp.isOpened():
                ret_i, f_inp = cap_inp.read()
                if ret_i:
                    top_right = cv2.resize(f_inp, (half_w, half_h))
                else:
                    top_right = np.zeros((half_h, half_w, 3), dtype=np.uint8)
            else:
                top_right = annot_frame[:half_h, half_w:, :]

            top_row = np.hstack((top_left, top_right))
            new_frame = np.vstack((top_row, bottom_row)).astype(np.uint8)
            writer.write(new_frame)

        cap_annot.release()
        if cap_seg: cap_seg.release()
        if cap_inp: cap_inp.release()
        writer.release()

        # Replace original
        os.replace(tmp_path, annot_path)
        self.ensure_h264(annot_path)
        print("  [HandInpaint] Updated video_annot.mp4 (top: seg | inpaint)")
