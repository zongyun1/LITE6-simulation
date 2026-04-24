"""Render one frame from the simulated ZED-2 camera and save it.

Uses the intrinsics + extrinsic from configs/task.yaml (copied from the
real-robot calibration in cv5551-s26-team-dcml/pour_water/*.npy) so the
rendered image comes from the same physical viewpoint the real camera
would have.

Outputs (under sapien_env/out/):
  zed_rgb.png      RGB preview
  zed_depth.npy    (H, W) float32, z-distance in camera frame, metres
  zed_xyz.npy      (H, W, 3) float32, per-pixel XYZ in camera frame, metres
  zed_K.npy        (3, 3) intrinsic matrix
  zed_T_cam_world.npy  (4, 4) camera pose in world frame (OpenCV convention)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot  # noqa: E402
from lite6_sapien.scene import PourScene   # noqa: E402


def _save_png(path: Path, rgb: np.ndarray) -> None:
    try:
        import cv2  # opencv-python is already a sapien/mplib dep
        bgr = rgb[..., ::-1].copy()
        cv2.imwrite(str(path), bgr)
        return
    except ImportError:
        pass
    # Fallback: raw NPY only.
    np.save(path.with_suffix(".npy"), rgb)


def main() -> None:
    scene = PourScene(ROOT / "configs" / "task.yaml")
    _ = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)

    # Let the cup settle on the table before snapping.
    for _ in range(100):
        scene.step()

    frame = scene.capture()

    out = ROOT / "out"
    out.mkdir(exist_ok=True)

    _save_png(out / "zed_rgb.png", frame["rgb"])
    np.save(out / "zed_depth.npy", frame["depth"])
    np.save(out / "zed_xyz.npy", frame["position"])
    np.save(out / "zed_K.npy", frame["K"])
    np.save(out / "zed_T_cam_world.npy", frame["T_cam_world"])

    h, w = frame["rgb"].shape[:2]
    valid = frame["depth"] > 0
    print(f"resolution:    {w} x {h}")
    print(f"intrinsic K:\n{frame['K']}")
    print(f"T_cam_world (OpenCV):\n{frame['T_cam_world']}")
    if valid.any():
        print(f"depth range:   {frame['depth'][valid].min():.3f} .. "
              f"{frame['depth'][valid].max():.3f} m   "
              f"({100 * valid.mean():.1f}% pixels hit)")
    else:
        print("depth range:   no valid pixels — camera may be clipping")
    print(f"wrote outputs to {out}")


if __name__ == "__main__":
    main()
