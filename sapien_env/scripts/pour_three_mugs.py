"""Three colored mugs, pick each up by the handle and pour into one cup.

Each 039_mug is spawned with an overridden render base color (red,
green, blue). The handle pose for each is computed from the actor's
world pose and the mesh's `functional_matrix` metadata — no vision in
this multi-mug demo, since adding 3 mugs makes the symmetry/SAM
heuristics ambiguous; the per-mug handle pose is exact instead.

Records video to recordings/.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import sapien
from sapien import Pose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lite6_sapien.robot import Lite6Robot                      # noqa: E402
from lite6_sapien.scene import PourScene, _Y_UP_TO_Z_UP, _quat_to_rot  # noqa: E402

OBJECTS_DIR = ROOT / "../objects"
MUG_MESH_DIR = (OBJECTS_DIR / "039_mug").resolve()
CUP_MESH_DIR = (OBJECTS_DIR / "021_cup").resolve()

# Mug spawn orientation: rotate +90 deg about world +Z so the handle
# (originally +Y in the actor frame) points toward world -X (the robot
# base). That keeps the side-grasp pose close to the arm's natural reach.
MUG_INIT_Q = (0.7071068, 0.0, 0.0, 0.7071068)
# Side grasp from -X side: gripper +Z -> world +X (forward into mug
# body), gripper +Y -> world -Y (finger slide perpendicular to bar).
SIDE_Q = (0.0, 0.7071068, 0.0, 0.7071068)
# Pour by tilting about world +X — mug top tips toward +Y where the
# receiving cup sits.
POUR_TILT_AXIS = (1.0, 0.0, 0.0)
POUR_TILT_RAD = 1.4                    # ~80 deg

# Override the upstream mesh scale so the mug body is 8 cm wide
# (default scale 0.08 -> 16.7 cm; 0.0383 -> 8.0 cm).
MUG_SCALE = [0.0383, 0.0383, 0.0383]
# Receiving cup scale (021_cup default 0.088 -> 8.7 cm; 0.05 -> 4.9 cm).
CUP_SCALE = [0.05, 0.05, 0.05]

TARGET_CUP_XY = (0.48, 0.00)          # 021_cup further forward, away from the mug row

# (xy_world, variant, color_rgba, label)
# Y-spacing 0.20 m so adjacent mug + handle footprints stay >12 cm apart;
# X=0.32 keeps reach short for both grasp and pour.
MUGS = [
    ((0.32, -0.22), 0, [1.00, 0.25, 0.25, 1.0], "red"),
    ((0.32,  0.00), 0, [0.25, 0.85, 0.30, 1.0], "green"),
    ((0.32, +0.22), 0, [0.30, 0.45, 1.00, 1.0], "blue"),
]


# ---------------------------------------------------------------- spawning
def spawn_colored_mug(scene: PourScene, xy, variant, color, label, table_top_z):
    visual = MUG_MESH_DIR / "visual" / f"base{variant}.glb"
    collision = MUG_MESH_DIR / "collision" / f"base{variant}.glb"
    meta = json.loads((MUG_MESH_DIR / f"model_data{variant}.json").read_text())
    scale = np.array(MUG_SCALE, dtype=float)            # override upstream scale
    extents = np.array(meta["extents"]) * scale

    builder = scene.scene.create_actor_builder()
    builder.add_multiple_convex_collisions_from_file(
        filename=str(collision), pose=_Y_UP_TO_Z_UP, scale=scale.tolist()
    )
    material = sapien.render.RenderMaterial(base_color=color, metallic=0.0, roughness=0.7)
    builder.add_visual_from_file(
        filename=str(visual), pose=_Y_UP_TO_Z_UP, scale=scale.tolist(),
        material=material,
    )
    mass = 0.10
    wx, wy, wz = extents[0], extents[2], extents[1]
    builder.set_mass_and_inertia(
        mass=mass, cmass_local_pose=Pose(),
        inertia=[(1 / 12) * mass * (wy * wy + wz * wz),
                 (1 / 12) * mass * (wx * wx + wz * wz),
                 (1 / 12) * mass * (wx * wx + wy * wy)],
    )
    builder.set_initial_pose(Pose(p=[xy[0], xy[1], table_top_z + 0.01],
                                   q=list(MUG_INIT_Q)))
    actor = builder.build(name=f"mug_{label}")
    return actor


def spawn_target_cup(scene: PourScene, xy, table_top_z):
    visual = CUP_MESH_DIR / "visual" / "base0.glb"
    collision = CUP_MESH_DIR / "collision" / "base0.glb"
    meta = json.loads((CUP_MESH_DIR / "model_data0.json").read_text())
    scale = np.array(CUP_SCALE, dtype=float)              # smaller cup
    extents = np.array(meta["extents"]) * scale

    builder = scene.scene.create_actor_builder()
    builder.add_multiple_convex_collisions_from_file(
        filename=str(collision), pose=_Y_UP_TO_Z_UP, scale=scale.tolist()
    )
    builder.add_visual_from_file(
        filename=str(visual), pose=_Y_UP_TO_Z_UP, scale=scale.tolist()
    )
    mass = 0.10
    wx, wy, wz = extents[0], extents[2], extents[1]
    builder.set_mass_and_inertia(
        mass=mass, cmass_local_pose=Pose(),
        inertia=[(1 / 12) * mass * (wy * wy + wz * wz),
                 (1 / 12) * mass * (wx * wx + wz * wz),
                 (1 / 12) * mass * (wx * wx + wy * wy)],
    )
    builder.set_initial_pose(Pose(p=[xy[0], xy[1], table_top_z + 0.01]))
    return builder.build(name="target_cup")


# -------------------------------------------------------- handle metadata
_MUG_META_CACHE = None


def _mug_handle_offset_actor():
    global _MUG_META_CACHE
    if _MUG_META_CACHE is None:
        meta = json.loads((MUG_MESH_DIR / "model_data0.json").read_text())
        fm = np.array(meta["functional_matrix"][0])
        # Use the override scale so the handle offset shrinks with the mug.
        handle_local = fm[:3, 3] * MUG_SCALE[0]
        R_yu_zu = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        _MUG_META_CACHE = R_yu_zu @ handle_local
    return _MUG_META_CACHE


def handle_world_from_actor(actor):
    pose = actor.pose
    R = _quat_to_rot(pose.q)
    return np.asarray(pose.p) + R @ _mug_handle_offset_actor()


# ----------------------------------------------------- recording + control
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
    axis = np.asarray(axis, dtype=float) / max(np.linalg.norm(axis), 1e-9)
    half = angle / 2
    s = np.sin(half)
    return (float(np.cos(half)), float(s * axis[0]),
            float(s * axis[1]), float(s * axis[2]))


def ik_solve(robot, pin, tcp_idx, qmask, target_local):
    cur = np.asarray(robot.articulation.get_qpos(), dtype=np.float64)
    return pin.compute_inverse_kinematics(
        tcp_idx, target_local, cur, qmask,
        eps=5e-4, max_iterations=500, dt=0.1, damp=1e-3,
    )


def move_to_world(robot, scene, pin, tcp_idx, qmask, target_world,
                  n_interp=80, steps_per=4, hold_steps=80, recorder=None,
                  label=""):
    """Direct Pinocchio IK + linear joint-space interpolation. Strict."""
    base_inv = robot.articulation.get_pose().inv()
    target_local = base_inv * target_world
    sol_q, ok, err = ik_solve(robot, pin, tcp_idx, qmask, target_local)
    err_norm = float(np.linalg.norm(err))
    if not ok:
        print(f"  [{label}] IK FAILED err={err_norm:.4f}", flush=True)
        return False
    arm_q_target = np.array([sol_q[i] for i in robot.arm_joint_idx])
    cur = np.array([robot.articulation.get_qpos()[i] for i in robot.arm_joint_idx])
    for a in np.linspace(0, 1, n_interp):
        robot.set_arm_target((1 - a) * cur + a * arm_q_target)
        step_record(scene, recorder, steps_per)
    step_record(scene, recorder, hold_steps)
    return True


# --------------------------------------------------- mplib obstacle helpers
def _sample_box_surface(center, size, padding=0.01, n=5) -> np.ndarray:
    """Return points on the surface of an axis-aligned box, with padding."""
    cx, cy, cz = center
    sx, sy, sz = (s + 2 * padding for s in size)
    half = np.array([sx, sy, sz]) / 2.0
    grid = np.linspace(-1.0, 1.0, n)
    pts = []
    for u in grid:
        for v in grid:
            for sign in (-1.0, 1.0):
                pts.append((sign * half[0], u * half[1], v * half[2]))   # ±X face
                pts.append((u * half[0], sign * half[1], v * half[2]))   # ±Y face
                pts.append((u * half[0], v * half[1], sign * half[2]))   # ±Z face
    return np.asarray(pts) + np.array([cx, cy, cz])


def _world_aabb(actor, padding=0.01) -> tuple[np.ndarray, np.ndarray]:
    """Return (center, size) of an axis-aligned bbox approximating the actor.

    Uses the actor's world pose + a hard-coded size estimate keyed off the
    spec passed to spawn (we don't compute the exact rotated AABB — a
    generous square box is enough for a ~1 cm collision margin).
    """
    pose_p = np.asarray(actor.pose.p)
    return pose_p, padding   # caller supplies size separately


_MUG_BBOX_SIZE = (0.10, 0.10, 0.12)         # generous box around scaled mug
_CUP_BBOX_SIZE = (0.07, 0.07, 0.06)         # generous box around scaled cup


def update_obstacles(planner, exclude_actor, mug_actors, target_cup) -> int:
    """Refresh mplib's environment point cloud with all static obstacles."""
    pts = []
    for actor in mug_actors:
        if actor is exclude_actor:
            continue
        pts.append(_sample_box_surface(actor.pose.p, _MUG_BBOX_SIZE, padding=0.01))
    pts.append(_sample_box_surface(target_cup.pose.p, _CUP_BBOX_SIZE, padding=0.01))
    cloud = np.concatenate(pts, axis=0)
    planner.update_point_cloud(cloud, resolution=0.01)
    return len(cloud)


def attach_held_mug(planner, robot, mug_actor) -> None:
    """Tell mplib that this mug is rigidly attached to the end-effector."""
    eef_pose = robot._links[robot.cfg["tcp_link"]].pose
    mug_pose = mug_actor.pose
    # T_mug_in_eef = inv(eef) * mug
    rel = eef_pose.inv() * mug_pose
    import mplib
    pose_in_eef = mplib.Pose(p=np.asarray(rel.p, dtype=float),
                              q=np.asarray(rel.q, dtype=float))
    planner.update_attached_box(list(_MUG_BBOX_SIZE), pose_in_eef)


def detach_held_mug(planner) -> None:
    try:
        planner.detach_object()
    except Exception:
        pass


def move_with_mplib(robot, scene, target_world, recorder, label, hold_steps=60,
                     steps_per_waypoint=2):
    """Collision-aware transport via mplib. Falls through to caller if
    planner unavailable or planning fails."""
    if robot._planner is None:
        return None
    qpath = robot.plan_pose(target_world)
    if qpath is None:
        return None
    print(f"  [{label}] mplib plan: {len(qpath)} waypoints", flush=True)
    for q in qpath:
        robot.set_arm_target(np.asarray(q[:len(robot.arm_joint_idx)]).reshape(-1))
        step_record(scene, recorder, steps_per_waypoint)
    step_record(scene, recorder, hold_steps)
    return True


def transport(robot, scene, pin, tcp_idx, qmask, target_world, recorder, label,
              **direct_kw):
    """Try mplib first; fall back to direct IK if it can't plan."""
    if move_with_mplib(robot, scene, target_world, recorder, label):
        return True
    print(f"  [{label}] mplib fell through, using direct IK", flush=True)
    return move_to_world(robot, scene, pin, tcp_idx, qmask, target_world,
                          recorder=recorder, label=label, **direct_kw)


def pour_one_mug(robot, scene, pin, tcp_idx, qmask, mug_actor, label, recorder,
                  table_top_z, mug_actors=None, target_cup=None):
    """Grasp this mug by its handle, pour into the receiving cup, place back."""
    handle_xyz = handle_world_from_actor(mug_actor)
    print(f"\n=== mug:{label}  handle XYZ = {handle_xyz.round(3)} ===", flush=True)

    # Side-pinch from -X side. TCP placed slightly past the bar in +X so
    # the fingertips land at bar's X; bar then sits between fingers in Y.
    tcp_x = float(handle_xyz[0]) + 0.008
    tcp_y = float(handle_xyz[1])
    tcp_z = float(handle_xyz[2])

    pour_tcp_x = TARGET_CUP_XY[0] - 0.04   # mug body extends +X from gripper
    pour_tcp_y = TARGET_CUP_XY[1]
    pour_tcp_z = table_top_z + 0.25        # higher pour clearance above the rim

    pour_q = quat_mul(axis_angle_quat(POUR_TILT_AXIS, POUR_TILT_RAD), SIDE_Q)

    Q = list(SIDE_Q)
    pre      = Pose(p=[tcp_x - 0.10, tcp_y, tcp_z], q=Q)   # back off in -X
    grasp    = Pose(p=[tcp_x,        tcp_y, tcp_z], q=Q)
    lift     = Pose(p=[tcp_x,        tcp_y, tcp_z + 0.15], q=Q)
    over_cup = Pose(p=[pour_tcp_x, pour_tcp_y - 0.06, pour_tcp_z], q=Q)
    pour     = Pose(p=[pour_tcp_x, pour_tcp_y - 0.06, pour_tcp_z], q=list(pour_q))
    after    = Pose(p=[pour_tcp_x, pour_tcp_y - 0.06, pour_tcp_z], q=Q)
    back     = Pose(p=[tcp_x,        tcp_y, tcp_z + 0.05], q=Q)
    place    = Pose(p=[tcp_x,        tcp_y, tcp_z],        q=Q)
    retreat  = Pose(p=[tcp_x,        tcp_y, tcp_z + 0.20], q=Q)

    robot.set_gripper(0.0)
    step_record(scene, recorder, 50)
    # Approach + grasp use direct IK (we want exact alignment on the handle).
    for tag, target, kw in [
        ("pre",      pre,      dict(n_interp=120)),
        ("grasp",    grasp,    dict(n_interp=80, hold_steps=40)),
    ]:
        if not move_to_world(robot, scene, pin, tcp_idx, qmask, target,
                              recorder=recorder, label=f"{label}/{tag}", **kw):
            return False
    print(f"  [{label}/close]", flush=True)
    robot.set_gripper(1.0)
    step_record(scene, recorder, 200)
    # Tell mplib about the static obstacles (other mugs + receiving cup)
    # and that this mug is now attached to the end-effector.
    if robot._planner is not None and mug_actors is not None and target_cup is not None:
        n_pts = update_obstacles(robot._planner, mug_actor, mug_actors, target_cup)
        attach_held_mug(robot._planner, robot, mug_actor)
        print(f"  [{label}/obstacles] {n_pts} env points + held mug attached",
              flush=True)
    # Transport waypoints via mplib (collision-aware), with direct-IK fallback.
    for tag, target in [
        ("lift",     lift),
        ("over_cup", over_cup),
        ("pour",     pour),
        ("after",    after),
        ("back",     back),
        ("place",    place),
    ]:
        if not transport(robot, scene, pin, tcp_idx, qmask, target,
                          recorder, f"{label}/{tag}"):
            return False
    print(f"  [{label}/release]", flush=True)
    robot.set_gripper(0.0)
    step_record(scene, recorder, 100)
    if robot._planner is not None:
        detach_held_mug(robot._planner)
    transport(robot, scene, pin, tcp_idx, qmask, retreat, recorder,
              f"{label}/retreat")
    return True


def main():
    print("[init] building scene", flush=True)
    scene = PourScene(ROOT / "configs" / "task.yaml")
    if scene.bottle is not None:
        scene.scene.remove_entity(scene.bottle.entity)
        scene.bottle = None
    # Drop the default mug from task.yaml; we'll spawn three new ones.
    if scene.cup is not None:
        scene.scene.remove_entity(scene.cup.entity)
        scene.cup = None

    table_top_z = float(scene.cfg["table"]["top_z"])
    mug_actors = [
        spawn_colored_mug(scene, xy, variant, color, label, table_top_z)
        for xy, variant, color, label in MUGS
    ]
    target_cup = spawn_target_cup(scene, TARGET_CUP_XY, table_top_z)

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
    video_path = out_dir / f"three_mugs_{stamp}.mp4"
    rec = FrameRecorder(scene, video_path, fps=30)
    print(f"[recording] {video_path}", flush=True)

    # Let the scene settle so handle poses are stable.
    robot.set_gripper(0.0)
    step_record(scene, rec, 250)

    # Snap an initial frame just for the overlay/debug.
    init_rgb = scene.capture()["rgb"]
    cv2.imwrite(str(out_dir / f"three_mugs_{stamp}_initial.png"),
                cv2.cvtColor(init_rgb, cv2.COLOR_RGB2BGR))

    try:
        for actor, (_, _, _, label) in zip(mug_actors, MUGS):
            ok = pour_one_mug(robot, scene, pin, tcp_idx, qmask, actor, label,
                               rec, table_top_z,
                               mug_actors=mug_actors, target_cup=target_cup)
            if not ok:
                print(f"[abort] mug:{label} failed", flush=True)
                break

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
