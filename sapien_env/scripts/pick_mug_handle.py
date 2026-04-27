"""Find the mug handle with SAM, prompted by a *point* from symmetry analysis.

Pipeline:
  1. Capture rgb + per-pixel position from the ZED.
  2. Above-table mask -> 2D centroid (mug body center in image).
  3. For each above-table pixel, compute distance from centroid.
     The N% farthest pixels live on the handle protrusion.
  4. Take the median of those handle-candidate pixels -> a single seed
     point on the handle.
  5. SAM, prompted with that point, returns a tight handle mask.
  6. Project mask -> 3D handle centroid.
  7. Top-down grasp.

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


class FrameRecorder:
    def __init__(self, scene: PourScene, path: Path, fps: int = 30):
        self.scene = scene
        cam_res = scene.cfg["camera"]["resolution"]
        self.writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
            (int(cam_res[0]), int(cam_res[1])),
        )
        self.fps = fps
        self._last = 0.0

    def tick(self) -> None:
        now = time.time()
        if now - self._last < 1.0 / self.fps:
            return
        rgb = self.scene.capture()["rgb"]
        self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self._last = now

    def close(self) -> None:
        self.writer.release()


def step_record(scene, recorder, n: int = 1) -> None:
    for _ in range(n):
        scene.step()
        if recorder is not None:
            recorder.tick()


def find_handle_seed_pixel(rgb: np.ndarray, pos_world: np.ndarray, valid: np.ndarray,
                            table_top_z: float):
    """Return (cx, cy) image pixel that's most likely on the handle."""
    above = (pos_world[..., 2] > table_top_z + 0.005) & \
            (pos_world[..., 2] < table_top_z + 0.20) & \
            (pos_world[..., 0] > 0.10) & valid
    if above.sum() < 50:
        raise RuntimeError("no mug pixels above table")
    ys, xs = np.where(above)
    body_cx = float(xs.mean())
    body_cy = float(ys.mean())
    # In image space, the handle protrusion is the cluster farthest from
    # the body centroid. Take the 90th-percentile-distance pixels.
    dist = np.sqrt((xs - body_cx) ** 2 + (ys - body_cy) ** 2)
    thresh = np.percentile(dist, 90)
    handle_idx = dist > thresh
    if handle_idx.sum() < 5:
        thresh = np.percentile(dist, 80)
        handle_idx = dist > thresh
    seed_x = int(np.median(xs[handle_idx]))
    seed_y = int(np.median(ys[handle_idx]))
    return seed_x, seed_y


def sam_mask_from_point(rgb: np.ndarray, point_xy, sam, sam_proc, device):
    pil = Image.fromarray(rgb)
    inputs = sam_proc(pil, input_points=[[[list(point_xy)]]],
                      return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = sam(**inputs, multimask_output=True)
    masks = sam_proc.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0][0]                # (n_masks, H, W)
    scores = outputs.iou_scores[0, 0]
    # Pick the SMALLEST mask among the multimask outputs — handle is small
    # and SAM's largest mask tends to grab the whole mug.
    areas = masks.float().sum(dim=(-2, -1)).numpy()
    print(f"  sam masks: areas={areas.astype(int).tolist()} "
          f"scores={[float(s) for s in scores]}", flush=True)
    # Prefer smallest mask whose score is reasonable.
    valid_idx = [i for i in range(len(scores)) if float(scores[i]) > 0.5]
    if not valid_idx:
        valid_idx = list(range(len(scores)))
    best = min(valid_idx, key=lambda i: areas[i])
    return masks[best].numpy().astype(bool), int(areas[best])


def ik_solve(robot, pin, tcp_idx, active_qmask, target_local: Pose):
    current_q = np.asarray(robot.articulation.get_qpos(), dtype=np.float64)
    return pin.compute_inverse_kinematics(
        tcp_idx, target_local, current_q, active_qmask,
        eps=5e-4, max_iterations=300, dt=0.1, damp=1e-3,
    )


def move_to_world(robot, scene, pin, tcp_idx, active_qmask, target_world: Pose,
                  n_interp=80, steps_per=4, hold_steps=80, recorder=None) -> bool:
    base_inv = robot.articulation.get_pose().inv()
    target_local = base_inv * target_world
    sol_q, ok, err = ik_solve(robot, pin, tcp_idx, active_qmask, target_local)
    if not ok:
        print(f"  [ik] failed err={float(np.linalg.norm(err)):.4f}", flush=True)
        return False
    arm_q_target = np.array([sol_q[i] for i in robot.arm_joint_idx])
    cur = np.array([robot.articulation.get_qpos()[i] for i in robot.arm_joint_idx])
    for a in np.linspace(0, 1, n_interp):
        robot.set_arm_target((1 - a) * cur + a * arm_q_target)
        step_record(scene, recorder, steps_per)
    step_record(scene, recorder, hold_steps)
    actual = np.asarray(robot.tcp_link.entity_pose.p)
    print(f"  target {np.asarray(target_world.p).round(3)}  actual {actual.round(3)}",
          flush=True)
    return True


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/7] device={device}", flush=True)
    print("[2/7] loading sam", flush=True)
    sam_proc = SamProcessor.from_pretrained(SAM_CKPT)
    sam = SamModel.from_pretrained(SAM_CKPT).to(device).eval()

    print("[3/7] building scene", flush=True)
    scene = PourScene(ROOT / "configs" / "task.yaml")
    if scene.bottle is not None:
        scene.scene.remove_entity(scene.bottle.entity)
        scene.bottle = None
    robot = Lite6Robot(scene.scene, scene.cfg["robot"], asset_root=ROOT)

    pin = robot.articulation.create_pinocchio_model()
    links = robot.articulation.get_links()
    tcp_idx = next(i for i, lk in enumerate(links) if lk.name == robot.cfg["tcp_link"])
    n_dof = robot.articulation.dof
    active_qmask = np.zeros(n_dof, dtype=np.int32)
    for i in robot.arm_joint_idx:
        active_qmask[i] = 1

    out_dir = ROOT / "recordings"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = out_dir / f"pick_mug_vlm2_{stamp}.mp4"
    rec = FrameRecorder(scene, video_path, fps=30)
    print(f"[recording] {video_path}", flush=True)

    robot.set_gripper(0.0)
    step_record(scene, rec, 200)

    print("[4/7] capture + handle seed + SAM", flush=True)
    frame = scene.capture()
    rgb = frame["rgb"]
    pos_cam = frame["position"]
    T_cw = frame["T_cam_world"]

    H, W = pos_cam.shape[:2]
    flat = pos_cam.reshape(-1, 3)
    pos_world = (T_cw @ np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1).T).T[:, :3]
    pos_world = pos_world.reshape(H, W, 3)
    valid = pos_cam[..., 2] != 0

    table_top_z = float(scene.cfg["table"]["top_z"])
    seed_x, seed_y = find_handle_seed_pixel(rgb, pos_world, valid, table_top_z)
    print(f"  seed pixel: ({seed_x}, {seed_y})", flush=True)

    handle_mask, area = sam_mask_from_point(rgb, (seed_x, seed_y), sam, sam_proc, device)
    print(f"  selected mask area: {area} px", flush=True)

    handle_pixels = handle_mask & valid
    if handle_pixels.sum() < 10:
        raise RuntimeError("vlm2: handle mask projects to too few valid 3D points")
    handle_pts = pos_world[handle_pixels]
    handle_xyz = handle_pts.mean(axis=0)
    print(f"  handle world XYZ: {handle_xyz.round(3)}", flush=True)

    overlay = rgb.copy()
    overlay[handle_mask] = (overlay[handle_mask] * 0.4 +
                            np.array([0, 255, 0]) * 0.6).astype(np.uint8)
    cv2.circle(overlay, (seed_x, seed_y), 18, (255, 0, 0), 4)
    cv2.imwrite(str(out_dir / f"pick_mug_vlm2_{stamp}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    grasp_xyz = [float(handle_xyz[0]), float(handle_xyz[1]),
                 float(handle_xyz[2]) - 0.025]
    pre_xyz   = [grasp_xyz[0], grasp_xyz[1], grasp_xyz[2] + 0.12]
    lift_xyz  = [grasp_xyz[0], grasp_xyz[1], grasp_xyz[2] + 0.15]
    Q = (0.0, 1.0, 0.0, 0.0)

    try:
        print("[5/7] pre-grasp", flush=True)
        if not move_to_world(robot, scene, pin, tcp_idx, active_qmask,
                             Pose(p=pre_xyz, q=list(Q)), recorder=rec):
            return
        print("[6/7] descend", flush=True)
        if not move_to_world(robot, scene, pin, tcp_idx, active_qmask,
                             Pose(p=grasp_xyz, q=list(Q)),
                             n_interp=60, hold_steps=40, recorder=rec):
            return
        print("       close", flush=True)
        robot.set_gripper(1.0)
        step_record(scene, rec, 250)
        print("[7/7] lift", flush=True)
        move_to_world(robot, scene, pin, tcp_idx, active_qmask,
                      Pose(p=lift_xyz, q=list(Q)), recorder=rec)

        z_after = float(scene.cup.pose.p[2])
        print(f"  mug z after lift: {z_after:.3f} "
              f"({'LIFTED' if z_after > 0.78 else 'NOT LIFTED'})", flush=True)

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
