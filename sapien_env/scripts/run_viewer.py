"""Open the SAPIEN viewer on the pour scene without running the task.

Useful for visually inspecting the scene, the loaded Lite6, and tuning
poses in ``configs/task.yaml``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import sapien

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot  # noqa: E402
from lite6_sapien.scene import PourScene   # noqa: E402


def main() -> None:
    scene = PourScene(ROOT / "configs" / "task.yaml")
    _robot = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)

    viewer = scene.scene.create_viewer()
    viewer.set_camera_xyz(x=1.2, y=-0.8, z=1.0)
    viewer.set_camera_rpy(r=0, p=-0.4, y=2.3)

    print("viewer ready — close window or Ctrl+C to exit")
    while not viewer.closed:
        scene.step()
        scene.update_render()
        viewer.render()


if __name__ == "__main__":
    main()
