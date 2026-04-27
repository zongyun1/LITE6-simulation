"""Cartesian TCP teleop + always-on ZED-camera video recording.

SAPIEN's viewer reserves W/A/S/D/F for its own fly-camera, so robot
controls live on a different key cluster:

  I/K     TCP +X / -X  (world frame, forward/back relative to robot base)
  J/L     TCP +Y / -Y  (left/right)
  U/N     TCP +Z / -Z  (up/down)
  O/M     wrist yaw + / -
  C/V     close / open gripper
  X       quit (or just close the viewer window)

Saves to sapien_env/recordings/demo_<timestamp>.mp4.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from sapien import Pose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot   # noqa: E402
from lite6_sapien.scene import PourScene    # noqa: E402


LIN_STEP = 0.004    # 4 mm per render frame while a translation key is held
ANG_STEP = 0.025    # ~1.4 deg per frame for yaw


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def yaw_quat(angle: float):
    return [float(np.cos(angle / 2)), 0.0, 0.0, float(np.sin(angle / 2))]


def main() -> None:
    print("[1/4] building scene", flush=True)
    scene = PourScene(ROOT / "configs" / "task.yaml")
    print("[2/4] loading robot", flush=True)
    robot = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)
    print("[3/4] preparing IK + recorder", flush=True)

    pin = robot.articulation.create_pinocchio_model()
    links = robot.articulation.get_links()
    tcp_idx = next(i for i, lk in enumerate(links) if lk.name == robot.cfg["tcp_link"])
    n_dof = robot.articulation.dof
    active_qmask = np.zeros(n_dof, dtype=np.int32)
    for i in robot.arm_joint_idx:
        active_qmask[i] = 1

    base_inv = robot.articulation.get_pose().inv()
    tcp_world = robot.tcp_link.pose
    target_local = base_inv * tcp_world  # start at current TCP

    out_dir = ROOT / "recordings"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"demo_{stamp}.mp4"
    cam_res = scene.cfg["camera"]["resolution"]   # [W, H]
    fps = 30
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (int(cam_res[0]), int(cam_res[1])),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {out_path}")
    print(f"[recording] {out_path} @ {cam_res[0]}x{cam_res[1]} {fps}fps", flush=True)

    print("[4/4] viewer up — focus the window then use keys", flush=True)
    viewer = scene.scene.create_viewer()
    viewer.set_camera_xyz(x=1.2, y=-0.8, z=1.0)
    viewer.set_camera_rpy(r=0, p=-0.4, y=2.3)

    last_capture = 0.0
    try:
        while not viewer.closed:
            win = viewer.window
            dx = LIN_STEP * (int(win.key_down("i")) - int(win.key_down("k")))
            dy = LIN_STEP * (int(win.key_down("j")) - int(win.key_down("l")))
            dz = LIN_STEP * (int(win.key_down("u")) - int(win.key_down("n")))
            dyaw = ANG_STEP * (int(win.key_down("o")) - int(win.key_down("m")))

            moved = bool(dx or dy or dz or dyaw)
            if moved:
                p = list(target_local.p)
                p[0] += dx
                p[1] += dy
                p[2] += dz
                q = target_local.q
                if dyaw:
                    q = quat_mul(yaw_quat(dyaw), q)
                target_local = Pose(p=p, q=q)

                current_q = np.asarray(robot.articulation.get_qpos(), dtype=np.float64)
                sol_q, ok, _err = pin.compute_inverse_kinematics(
                    tcp_idx, target_local, current_q, active_qmask,
                    eps=1e-3, max_iterations=100, dt=0.1, damp=1e-3,
                )
                if ok:
                    arm_q = np.array([sol_q[i] for i in robot.arm_joint_idx])
                    robot.set_arm_target(arm_q)
                else:
                    # Couldn't reach — undo the target step so we don't drift.
                    target_local = base_inv * robot.tcp_link.pose

            if win.key_down("c"):
                robot.set_gripper(1.0)
            elif win.key_down("v"):
                robot.set_gripper(0.0)
            if win.key_down("x"):
                break

            scene.step()
            scene.update_render()
            viewer.render()

            now = time.time()
            if now - last_capture >= 1.0 / fps:
                frame = scene.capture()["rgb"]
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                last_capture = now
    finally:
        writer.release()
        print(f"[recording] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
