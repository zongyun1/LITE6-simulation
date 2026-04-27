"""Vision-guided handle grasp + pour into a second cup.

Pipeline:
  1. Spawn a target cup (procedural cylinder) on the table.
  2. SAM-with-point vision to localise the mug handle.
  3. Side-approach grasp on the handle bar.
  4. Lift the mug.
  5. Move the gripper so the mug body hangs above the target cup.
  6. Tilt the wrist around world -Y to pour (rotates the mug top
     toward the cup).
  7. Hold, untilt, place the mug back, release, retreat.

Records video to recordings/.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sapien import Pose
from transformers import SamModel, SamProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot   # noqa: E402
from lite6_sapien.scene import PourScene    # noqa: E402

SAM_CKPT = "facebook/sam-vit-base"
SIDE_Q = (0.5, 0.5, 0.5, -0.5)            # gripper +Z -> world -Y, +Y -> +X

TARGET_CUP_XY = (0.42, -0.10)             # 021_cup position on the table (+X of mug)
POUR_TILT_RAD = 1.7                        # ~97 deg


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def axis_angle_quat(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    half = angle / 2.0
    s = np.sin(half)
    return (float(np.cos(half)), float(s * axis[0]),
            float(s * axis[1]), float(s * axis[2]))


def add_target_cup(scene: PourScene, xy, table_top_z):
    """Spawn the RoboTwin2.0 021_cup mesh as the receiving cup."""
    spec = {
        "mesh_dir": "../../objects/021_cup",
        "variant": 0,
        "mass": 0.10,
        "position": [xy[0], xy[1], table_top_z + 0.01],
    }
    return scene._add_mesh_object("target_cup", spec)


class FrameRecorder:
    def __init__(self, scene, path, fps=30):
        self.scene = scene
        cam_res = scene.cfg["camera"]["resolution"]
        self.writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
            (int(cam_res[0]), int(cam_res[1])),
        )
        self.fps = fps
        self._last = 0.0

    def tick(self):
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return
        self.writer.write(cv2.cvtColor(self.scene.capture()["rgb"], cv2.COLOR_RGB2BGR))
        self._last = now

    def close(self):
        self.writer.release()


def step_record(scene, rec, n=1):
    for _ in range(n):
        scene.step()
        if rec is not None:
            rec.tick()


def find_handle_seed_pixel(pos_world, valid, table_top_z):
    above = (pos_world[..., 2] > table_top_z + 0.005) & \
            (pos_world[..., 2] < table_top_z + 0.20) & \
            (pos_world[..., 0] > 0.10) & valid
    ys, xs = np.where(above)
    cx, cy = float(xs.mean()), float(ys.mean())
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    thresh = np.percentile(dist, 90)
    handle_idx = dist > thresh
    if handle_idx.sum() < 5:
        thresh = np.percentile(dist, 80)
        handle_idx = dist > thresh
    return int(np.median(xs[handle_idx])), int(np.median(ys[handle_idx]))


def sam_handle_mask(rgb, point_xy, sam, sam_proc, device):
    pil = Image.fromarray(rgb)
    inputs = sam_proc(pil, input_points=[[[list(point_xy)]]],
                      return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = sam(**inputs, multimask_output=True)
    masks = sam_proc.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0][0]
    scores = outputs.iou_scores[0, 0]
    areas = masks.float().sum(dim=(-2, -1)).numpy()
    print(f"  sam areas={areas.astype(int).tolist()} "
          f"scores={[round(float(s), 2) for s in scores]}", flush=True)
    valid_idx = [i for i in range(len(scores)) if float(scores[i]) > 0.5] or list(range(len(scores)))
    return masks[min(valid_idx, key=lambda i: areas[i])].numpy().astype(bool)


def ik_solve(robot, pin, tcp_idx, qmask, target_local):
    cur = np.asarray(robot.articulation.get_qpos(), dtype=np.float64)
    return pin.compute_inverse_kinematics(
        tcp_idx, target_local, cur, qmask,
        eps=5e-4, max_iterations=500, dt=0.1, damp=1e-3,
    )


def move_to_world(robot, scene, pin, tcp_idx, qmask, target_world,
                  n_interp=80, steps_per=4, hold_steps=80, recorder=None,
                  label=""):
    base_inv = robot.articulation.get_pose().inv()
    target_local = base_inv * target_world
    sol_q, ok, err = ik_solve(robot, pin, tcp_idx, qmask, target_local)
    if not ok:
        print(f"  [{label}] [ik] FAILED err={float(np.linalg.norm(err)):.4f}",
              flush=True)
        return False
    arm_q_target = np.array([sol_q[i] for i in robot.arm_joint_idx])
    cur = np.array([robot.articulation.get_qpos()[i] for i in robot.arm_joint_idx])
    for a in np.linspace(0, 1, n_interp):
        robot.set_arm_target((1 - a) * cur + a * arm_q_target)
        step_record(scene, recorder, steps_per)
    step_record(scene, recorder, hold_steps)
    actual = np.asarray(robot.tcp_link.entity_pose.p)
    print(f"  [{label}] target {np.asarray(target_world.p).round(3)}  "
          f"actual {actual.round(3)}", flush=True)
    return True


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] device={device}", flush=True)
    sam_proc = SamProcessor.from_pretrained(SAM_CKPT)
    sam = SamModel.from_pretrained(SAM_CKPT).to(device).eval()

    scene = PourScene(ROOT / "configs" / "task.yaml")
    if scene.bottle is not None:
        scene.scene.remove_entity(scene.bottle.entity)
        scene.bottle = None
    table_top_z = float(scene.cfg["table"]["top_z"])
    # NOTE: target cup is added *after* vision so the symmetry-based
    # outlier finder only sees the mug.
    robot = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)

    pin = robot.articulation.create_pinocchio_model()
    links = robot.articulation.get_links()
    tcp_idx = next(i for i, lk in enumerate(links) if lk.name == robot.cfg["tcp_link"])
    n_dof = robot.articulation.dof
    qmask = np.zeros(n_dof, dtype=np.int32)
    for i in robot.arm_joint_idx:
        qmask[i] = 1

    out_dir = ROOT / "recordings"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = out_dir / f"pour_{stamp}.mp4"
    rec = FrameRecorder(scene, video_path, fps=30)
    print(f"[recording] {video_path}", flush=True)

    robot.set_gripper(0.0)
    step_record(scene, rec, 200)

    # ---------- vision ----------
    frame = scene.capture()
    rgb = frame["rgb"]
    pos_cam = frame["position"]
    T_cw = frame["T_cam_world"]
    H, W = pos_cam.shape[:2]
    flat = pos_cam.reshape(-1, 3)
    pos_world = (T_cw @ np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1).T).T[:, :3]
    pos_world = pos_world.reshape(H, W, 3)
    valid = pos_cam[..., 2] != 0

    seed = find_handle_seed_pixel(pos_world, valid, table_top_z)
    print(f"[vision] seed pixel {seed}", flush=True)
    handle_mask = sam_handle_mask(rgb, seed, sam, sam_proc, device)
    handle_xyz = pos_world[handle_mask & valid].mean(axis=0)
    print(f"[vision] handle XYZ {handle_xyz.round(3)}", flush=True)

    overlay = rgb.copy()
    overlay[handle_mask] = (overlay[handle_mask] * 0.4 +
                            np.array([0, 255, 0]) * 0.6).astype(np.uint8)
    cv2.imwrite(str(out_dir / f"pour_{stamp}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Now that vision is done, drop the receiving cup onto the table.
    add_target_cup(scene, TARGET_CUP_XY, table_top_z)
    step_record(scene, rec, 200)

    # ---------- waypoints ----------
    tcp_x = float(handle_xyz[0])
    tcp_y_grasp = float(handle_xyz[1]) - 0.008
    tcp_z_grasp = float(handle_xyz[2])

    # Mug body hangs in -Y from TCP. To park the body over the target
    # cup, offset TCP in +Y by ~75 mm so the mug centre lands on the cup.
    pour_tcp_x = TARGET_CUP_XY[0]
    pour_tcp_y = TARGET_CUP_XY[1] + 0.08
    pour_tcp_z = table_top_z + 0.18   # clears the cup rim while staying inside arm reach

    pre_grasp = Pose(p=[tcp_x, tcp_y_grasp + 0.10, tcp_z_grasp], q=list(SIDE_Q))
    grasp     = Pose(p=[tcp_x, tcp_y_grasp,         tcp_z_grasp], q=list(SIDE_Q))
    lift      = Pose(p=[tcp_x, tcp_y_grasp,         tcp_z_grasp + 0.15], q=list(SIDE_Q))
    over_cup  = Pose(p=[pour_tcp_x, pour_tcp_y,     pour_tcp_z], q=list(SIDE_Q))
    pour_q    = quat_mul(axis_angle_quat([0, -1, 0], POUR_TILT_RAD), SIDE_Q)
    pour      = Pose(p=[pour_tcp_x, pour_tcp_y,     pour_tcp_z], q=list(pour_q))
    place     = Pose(p=[tcp_x, tcp_y_grasp,         tcp_z_grasp], q=list(SIDE_Q))
    retreat   = Pose(p=[tcp_x, tcp_y_grasp + 0.10, tcp_z_grasp], q=list(SIDE_Q))

    try:
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, pre_grasp,
                             n_interp=120, recorder=rec, label="pre"):
            return
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, grasp,
                             n_interp=80, hold_steps=40, recorder=rec, label="grasp"):
            return
        print("[close]", flush=True)
        robot.set_gripper(1.0)
        step_record(scene, rec, 250)
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, lift,
                             n_interp=80, recorder=rec, label="lift"):
            return
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, over_cup,
                             n_interp=160, recorder=rec, label="over_cup"):
            return
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, pour,
                             n_interp=120, hold_steps=200, recorder=rec, label="pour"):
            return
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, over_cup,
                             n_interp=120, recorder=rec, label="untilt"):
            return
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, place,
                             n_interp=160, recorder=rec, label="place"):
            return
        print("[release]", flush=True)
        robot.set_gripper(0.0)
        step_record(scene, rec, 150)
        move_to_world(robot, scene, pin, tcp_idx, qmask, retreat,
                      n_interp=80, recorder=rec, label="retreat")

        viewer = scene.scene.create_viewer()
        viewer.set_camera_xyz(x=1.2, y=-0.8, z=1.0)
        viewer.set_camera_rpy(r=0, p=-0.4, y=2.3)
        print("done — close window to exit", flush=True)
        while not viewer.closed:
            scene.step()
            scene.update_render()
            viewer.render()
            rec.tick()
    finally:
        rec.close()
        print(f"[recording] saved {video_path}", flush=True)


if __name__ == "__main__":
    main()
