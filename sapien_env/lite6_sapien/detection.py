"""Vision-only object detection for the Lite6 scene.

Pipeline:
  1. Capture the ZED-2 frame.
  2. Mask above-table pixels (per-pixel world Z + workspace bounds).
  3. Connected components on the mask -> one blob per object.
  4. For each blob: refine with a SAM point prompt to get a tight mask.
  5. Compute 3D centroid + axis-aligned bbox in world frame.
  6. Classify mug vs cup via height + width thresholds.

Returns a list of `Detection` records — no privileged poses used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor


SAM_CKPT = "facebook/sam-vit-base"


@dataclass
class Detection:
    """A single object detected in the scene."""
    label: str                       # e.g. "mug_0", "cup_0"
    kind: str                        # "mug" or "cup"
    world_xyz: np.ndarray            # (3,) — centroid in world frame
    world_extents: np.ndarray        # (3,) — AABB extents (X, Y, Z)
    image_bbox: tuple[int, int, int, int]   # (x0, y0, x1, y1)
    image_mask: np.ndarray = field(repr=False)   # (H, W) bool


class ObjectDetector:
    """Holds SAM weights so multiple detect() calls share the model."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = SamProcessor.from_pretrained(SAM_CKPT)
        self.model = SamModel.from_pretrained(SAM_CKPT).to(self.device).eval()

    # ---------------------------------------------------------- coarse mask
    @staticmethod
    def _world_pos_image(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        pos_cam = frame["position"]
        T_cw = frame["T_cam_world"]
        H, W = pos_cam.shape[:2]
        flat = pos_cam.reshape(-1, 3)
        ones = np.ones((flat.shape[0], 1), dtype=flat.dtype)
        pos_world = (T_cw @ np.concatenate([flat, ones], axis=1).T).T[:, :3]
        valid = pos_cam[..., 2] != 0
        return pos_world.reshape(H, W, 3), valid

    def _above_table_blobs(self, frame: dict[str, Any], table_top_z: float,
                            min_blob_area: int = 200):
        pos_world, valid = self._world_pos_image(frame)
        in_z = (pos_world[..., 2] > table_top_z + 0.005) & \
               (pos_world[..., 2] < table_top_z + 0.20)
        on_workspace = pos_world[..., 0] > 0.10
        mask = (valid & in_z & on_workspace).astype(np.uint8)

        # Morphological close to merge handle + body before splitting.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        n, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        blobs = []
        for i in range(1, n):  # skip background label 0
            if stats[i, cv2.CC_STAT_AREA] < min_blob_area:
                continue
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            w  = int(stats[i, cv2.CC_STAT_WIDTH])
            h  = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx = int(round(centroids[i, 0]))
            cy = int(round(centroids[i, 1]))
            blobs.append({
                "bbox": (x0, y0, x0 + w, y0 + h),
                "centroid_px": (cx, cy),
                "blob_mask": (labels == i),
            })
        return blobs, pos_world, valid

    # ----------------------------------------------------------- SAM refine
    def _sam_refine(self, rgb: np.ndarray, point_xy: tuple[int, int]) -> np.ndarray:
        pil = Image.fromarray(rgb)
        inputs = self.proc(pil, input_points=[[[list(point_xy)]]],
                           return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs, multimask_output=True)
        masks = self.proc.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0][0]
        scores = out.iou_scores[0, 0]
        # Use the LARGEST valid mask: handle + body for a mug (the smallest
        # SAM mask tends to be just the handle, which under-counts the
        # object's footprint).
        areas = masks.float().sum(dim=(-2, -1)).numpy()
        valid = [i for i in range(len(scores)) if float(scores[i]) > 0.5]
        if not valid:
            valid = list(range(len(scores)))
        best = max(valid, key=lambda i: areas[i])
        return masks[best].numpy().astype(bool)

    # --------------------------------------------------------- main entry
    def detect(self, scene, table_top_z: float | None = None) -> list[Detection]:
        if table_top_z is None:
            table_top_z = float(scene.cfg["table"]["top_z"])
        frame = scene.capture()
        rgb = frame["rgb"]
        blobs, pos_world, valid = self._above_table_blobs(frame, table_top_z)

        detections: list[Detection] = []
        mug_idx = cup_idx = 0
        for b in blobs:
            mask = self._sam_refine(rgb, b["centroid_px"])
            mask &= valid
            if mask.sum() < 50:
                continue
            pts = pos_world[mask]
            world_xyz = pts.mean(axis=0)
            world_extents = pts.max(axis=0) - pts.min(axis=0)

            # Classify: a 039_mug at our scale has Z extent ~5 cm and >=2.5
            # cm Y span (handle protrusion). 021_cup at our scale has Z ~5
            # cm but Y/X span <5 cm and no handle.
            xy_extent = float(max(world_extents[0], world_extents[1]))
            kind = "mug" if xy_extent > 0.060 else "cup"
            if kind == "mug":
                label = f"mug_{mug_idx}"; mug_idx += 1
            else:
                label = f"cup_{cup_idx}"; cup_idx += 1

            detections.append(Detection(
                label=label, kind=kind,
                world_xyz=world_xyz, world_extents=world_extents,
                image_bbox=b["bbox"], image_mask=mask,
            ))
        return detections


# ---------------------------------------------------------- debug overlay
def draw_overlay(rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
    img = rgb.copy()
    palette = {
        "mug": (0, 255, 0),
        "cup": (0, 200, 255),
    }
    for d in detections:
        color = palette.get(d.kind, (255, 0, 0))
        img[d.image_mask] = (img[d.image_mask] * 0.45 +
                             np.array(color) * 0.55).astype(np.uint8)
        x0, y0, x1, y1 = d.image_bbox
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
        cv2.putText(
            img,
            f"{d.label} ({d.world_xyz[0]:+.2f},{d.world_xyz[1]:+.2f},{d.world_xyz[2]:.2f})",
            (x0, max(40, y0 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
        )
    return img
