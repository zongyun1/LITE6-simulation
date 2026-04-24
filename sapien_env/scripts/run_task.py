"""Execute the grasp-and-pour task in the SAPIEN viewer."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot   # noqa: E402
from lite6_sapien.scene import PourScene    # noqa: E402
from lite6_sapien.task import GraspPourTask # noqa: E402


def main() -> None:
    scene = PourScene(ROOT / "configs" / "task.yaml")
    robot = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)
    task = GraspPourTask(scene, robot)

    if scene.cfg["sim"].get("viewer", True):
        viewer = scene.scene.create_viewer()
        viewer.set_camera_xyz(x=1.2, y=-0.8, z=1.0)
        viewer.set_camera_rpy(r=0, p=-0.4, y=2.3)

        # Run the task on a worker thread so viewer.render() keeps the GUI alive.
        t = threading.Thread(target=task.run, daemon=True)
        t.start()
        while not viewer.closed:
            scene.update_render()
            viewer.render()
    else:
        task.run()


if __name__ == "__main__":
    main()
