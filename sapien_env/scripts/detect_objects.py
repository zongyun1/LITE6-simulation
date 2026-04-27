"""Run vision-only object detection on the current scene.

Spawns the same 4 colored mugs + receiving cup as pour_three_mugs.py,
runs the detector, prints each detection, and writes an overlay PNG.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.scene import PourScene                           # noqa: E402
from lite6_sapien.detection import ObjectDetector, draw_overlay     # noqa: E402
from lite6_sapien.vlm_labeler import label_with_gpt, gpt_available  # noqa: E402

# Reuse the same spawn helpers from the pour script.
sys.path.insert(0, str(ROOT / "scripts"))
from pour_three_mugs import (                                       # noqa: E402
    spawn_colored_mug, spawn_target_cup, MUGS, TARGET_CUP_XY,
)


def main() -> None:
    print("[1/4] building scene", flush=True)
    scene = PourScene(ROOT / "configs" / "task.yaml")
    if scene.bottle is not None:
        scene.scene.remove_entity(scene.bottle.entity)
    if scene.cup is not None:
        scene.scene.remove_entity(scene.cup.entity)

    table_top_z = float(scene.cfg["table"]["top_z"])
    for xy, variant, color, label in MUGS:
        spawn_colored_mug(scene, xy, variant, color, label, table_top_z)
    spawn_target_cup(scene, TARGET_CUP_XY, table_top_z)

    print("[2/4] settling", flush=True)
    for _ in range(250):
        scene.step()

    print("[3/4] loading SAM + detecting", flush=True)
    detector = ObjectDetector()
    detections = detector.detect(scene)

    rgb_for_vlm = scene.capture()["rgb"]
    if gpt_available():
        print("[3.5/4] tagging with GPT-4o-mini", flush=True)
        detections = label_with_gpt(rgb_for_vlm, detections)

    print(f"[4/4] {len(detections)} detections:", flush=True)
    for d in detections:
        ext = d.world_extents
        print(f"  {d.label:<8} kind={d.kind:<3}  "
              f"xyz=({d.world_xyz[0]:+.3f},{d.world_xyz[1]:+.3f},{d.world_xyz[2]:.3f})  "
              f"extents=({ext[0]:.2f},{ext[1]:.2f},{ext[2]:.2f}) m",
              flush=True)

    out_dir = ROOT / "recordings"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rgb = scene.capture()["rgb"]
    overlay = draw_overlay(rgb, detections)
    path = out_dir / f"detect_{stamp}.png"
    cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"[overlay] {path}", flush=True)


if __name__ == "__main__":
    main()
