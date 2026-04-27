"""Cycle the Lite6 gripper open and closed in the SAPIEN viewer."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot   # noqa: E402
from lite6_sapien.scene import PourScene    # noqa: E402


def cycle_gripper(robot: Lite6Robot, cycles: int = 4, hold_s: float = 1.0) -> None:
    for i in range(cycles):
        print(f"[gripper] cycle {i + 1}/{cycles}: open")
        robot.set_gripper(0.0)
        time.sleep(hold_s)
        print(f"[gripper] cycle {i + 1}/{cycles}: close")
        robot.set_gripper(1.0)
        time.sleep(hold_s)
    print("[gripper] done")


def main() -> None:
    scene = PourScene(ROOT / "configs" / "task.yaml")
    robot = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)

    viewer = scene.scene.create_viewer()
    viewer.set_camera_xyz(x=1.2, y=-0.8, z=1.0)
    viewer.set_camera_rpy(r=0, p=-0.4, y=2.3)

    t = threading.Thread(target=cycle_gripper, args=(robot,), daemon=True)
    t.start()
    while not viewer.closed:
        scene.step()
        scene.update_render()
        viewer.render()


if __name__ == "__main__":
    main()
