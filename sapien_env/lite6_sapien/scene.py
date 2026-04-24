"""SAPIEN scene for the grasp-and-pour task.

Builds the static world (ground, table, lighting) and the two manipulanda
(bottle + cup) from a YAML config. The robot is added separately by
``Lite6Robot``; keeping the scene agnostic makes it trivial to swap the
arm for a different URDF later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sapien
import yaml
from sapien import Pose

# Rotation that carries +Y up (glTF convention) to +Z up (SAPIEN world).
# Quaternion (w, x, y, z) for +90 deg about +X.
_Y_UP_TO_Z_UP = Pose(q=[0.7071068, 0.7071068, 0.0, 0.0])

# Rotation that carries a SAPIEN camera-entity frame (+X forward, +Y left,
# +Z up — ROS convention) into the OpenCV image frame (+X right, +Y down,
# +Z forward). Our saved calibration extrinsics are OpenCV, so we apply
# this rotation when placing the camera entity so the rendered image
# aligns with what the real ZED sees from the same physical pose.
_OPENCV_FROM_ENTITY = np.array([
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],
])


def _rot_to_quat(R: np.ndarray) -> list[float]:
    """3x3 rotation matrix -> (w, x, y, z) quaternion."""
    m = np.asarray(R, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return [float(w), float(x), float(y), float(z)]


def _quat_to_rot(q: Any) -> np.ndarray:
    """(w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz),     2 * (xy - wz),     2 * (xz + wy)],
        [2 * (xy + wz),     1 - 2 * (xx + zz),     2 * (yz - wx)],
        [2 * (xz - wy),         2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=float)


def _rpy_to_rot(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@dataclass
class BodyHandle:
    """Thin handle for a spawned rigid body + its config entry."""
    entity: sapien.Entity
    spec: dict[str, Any]

    @property
    def pose(self) -> Pose:
        return self.entity.pose


class PourScene:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        with self.config_path.open() as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

        sim_cfg = self.cfg["sim"]
        self.scene = sapien.Scene()
        self.scene.set_timestep(sim_cfg["timestep"])

        self._add_ground()
        self._add_lighting()
        self.table = self._add_table(self.cfg["table"])
        self.bottle = self._add_cylinder("bottle", self.cfg["bottle"], static=False)
        cup_spec = self.cfg["cup"]
        if "mesh_dir" in cup_spec:
            self.cup = self._add_mesh_object("cup", cup_spec)
        else:
            self.cup = self._add_cylinder("cup", cup_spec, static=False)

        self.camera = None
        if "camera" in self.cfg:
            self.camera = self._add_camera(self.cfg["camera"], self.cfg["robot"]["base_pose"])

    # ---------- scene construction ----------
    def _add_ground(self) -> None:
        self.scene.add_ground(altitude=0.0)

    def _add_lighting(self) -> None:
        self.scene.set_ambient_light([0.35, 0.35, 0.4])
        self.scene.add_directional_light(
            direction=[-0.5, 0.1, -0.9], color=[0.9, 0.9, 0.9], shadow=True
        )
        self.scene.add_point_light([0.5, 0.5, 1.5], [0.6, 0.6, 0.6])

    def _add_table(self, spec: dict[str, Any]) -> BodyHandle:
        """Build a table as a top slab supported by four legs.

        Config:
          top_size:       [x, y, z]  full dimensions of the top slab
          top_z:          z of the table's top surface (world)
          top_center_xy:  [x, y]     horizontal position of the top centre
          leg_size:       [x, y]     leg cross-section (default 0.04 x 0.04)
          leg_inset:      distance from top edge to leg centre (default 0.05)
          color:          [r, g, b, a]
        """
        top_size = np.array(spec["top_size"], dtype=float)
        top_z = float(spec["top_z"])
        top_cx, top_cy = spec["top_center_xy"]
        color = spec["color"]
        leg_xy = np.array(spec.get("leg_size", [0.04, 0.04]), dtype=float)
        leg_inset = float(spec.get("leg_inset", 0.05))

        top_half = top_size / 2.0
        top_center_z = top_z - top_half[2]
        leg_top_z = top_z - top_size[2]      # bottom face of top slab
        leg_half_h = leg_top_z / 2.0         # legs run from floor to top slab bottom
        leg_half = [leg_xy[0] / 2.0, leg_xy[1] / 2.0, leg_half_h]

        dx = top_half[0] - leg_inset - leg_xy[0] / 2.0
        dy = top_half[1] - leg_inset - leg_xy[1] / 2.0
        leg_centers = [
            (top_cx + dx, top_cy + dy),
            (top_cx + dx, top_cy - dy),
            (top_cx - dx, top_cy + dy),
            (top_cx - dx, top_cy - dy),
        ]

        builder = self.scene.create_actor_builder()
        builder.add_box_collision(
            pose=Pose(p=[top_cx, top_cy, top_center_z]), half_size=top_half.tolist()
        )
        builder.add_box_visual(
            pose=Pose(p=[top_cx, top_cy, top_center_z]),
            half_size=top_half.tolist(), material=color,
        )
        for cx, cy in leg_centers:
            builder.add_box_collision(
                pose=Pose(p=[cx, cy, leg_half_h]), half_size=leg_half
            )
            builder.add_box_visual(
                pose=Pose(p=[cx, cy, leg_half_h]), half_size=leg_half, material=color
            )
        table = builder.build_static(name="table")
        return BodyHandle(entity=table, spec=spec)

    def _add_cylinder(self, name: str, spec: dict[str, Any], static: bool) -> BodyHandle:
        r, h = float(spec["radius"]), float(spec["height"])
        builder = self.scene.create_actor_builder()
        builder.add_cylinder_collision(radius=r, half_length=h / 2.0)
        builder.add_cylinder_visual(radius=r, half_length=h / 2.0, material=spec["color"])
        if not static:
            mass = float(spec.get("mass", 0.1))
            # Diagonal inertia for a solid cylinder about its centre of mass.
            ixx = iyy = (1.0 / 12.0) * mass * (3 * r * r + h * h)
            izz = 0.5 * mass * r * r
            builder.set_mass_and_inertia(
                mass=mass, cmass_local_pose=Pose(), inertia=[ixx, iyy, izz]
            )
        # SAPIEN cylinders extend along +x; rotate so the axis is +z.
        upright = Pose(q=[0.7071068, 0.0, 0.7071068, 0.0])
        builder.set_initial_pose(Pose(p=spec["position"]) * upright)
        body = builder.build_static(name=name) if static else builder.build(name=name)
        return BodyHandle(entity=body, spec=spec)

    def _add_mesh_object(self, name: str, spec: dict[str, Any]) -> BodyHandle:
        """Load a dynamic actor from a RoboTwin2.0-style object folder.

        Expected layout under ``spec['mesh_dir']``:
          visual/baseN.glb, collision/baseN.glb, model_dataN.json
        ``N`` selected by ``spec.get('variant', 0)``.
        """
        mesh_dir = Path(spec["mesh_dir"])
        if not mesh_dir.is_absolute():
            mesh_dir = (self.config_path.parent / mesh_dir).resolve()
        variant = int(spec.get("variant", 0))
        visual = mesh_dir / "visual" / f"base{variant}.glb"
        collision = mesh_dir / "collision" / f"base{variant}.glb"
        meta_path = mesh_dir / f"model_data{variant}.json"
        if not visual.exists() or not collision.exists():
            raise FileNotFoundError(f"missing mesh for {name}: {visual} / {collision}")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        scale = np.array(spec.get("scale", meta.get("scale", [1.0, 1.0, 1.0])), dtype=float)

        builder = self.scene.create_actor_builder()
        builder.add_multiple_convex_collisions_from_file(
            filename=str(collision), pose=_Y_UP_TO_Z_UP, scale=scale.tolist()
        )
        builder.add_visual_from_file(
            filename=str(visual), pose=_Y_UP_TO_Z_UP, scale=scale.tolist()
        )
        mass = float(spec.get("mass", 0.1))
        extents_mesh = np.array(meta.get("extents", [1.0, 1.0, 1.0])) * scale
        # Mesh X/Y/Z → world X/Z/Y after the Y-up→Z-up rotation.
        wx, wy, wz = extents_mesh[0], extents_mesh[2], extents_mesh[1]
        ixx = (1.0 / 12.0) * mass * (wy * wy + wz * wz)
        iyy = (1.0 / 12.0) * mass * (wx * wx + wz * wz)
        izz = (1.0 / 12.0) * mass * (wx * wx + wy * wy)
        builder.set_mass_and_inertia(
            mass=mass, cmass_local_pose=Pose(), inertia=[ixx, iyy, izz]
        )
        builder.set_initial_pose(Pose(p=spec["position"]))
        body = builder.build(name=name)
        return BodyHandle(entity=body, spec=spec)

    def _add_camera(self, spec: dict[str, Any], base_pose: list[float]) -> Any:
        """Spawn a SAPIEN camera with ZED-2 factory intrinsics at the
        calibrated camera-in-robot pose.

        Expected spec keys:
          resolution: [W, H]            image size, px
          intrinsic_matrix: 3x3 K       fx, fy, cx, cy (OpenCV)
          extrinsic_in_robot: 4x4       T_camera_in_robot (OpenCV cam frame)
          near, far                     clipping planes, m
          name                          SAPIEN entity name
        """
        K = np.asarray(spec["intrinsic_matrix"], dtype=float)
        T_cam_in_robot = np.asarray(spec["extrinsic_in_robot"], dtype=float)
        width, height = int(spec["resolution"][0]), int(spec["resolution"][1])
        near = float(spec.get("near", 0.05))
        far = float(spec.get("far", 10.0))

        # Robot base pose in world (SAPIEN world frame).
        base_p = np.array(base_pose[:3], dtype=float)
        base_R = _rpy_to_rot(*base_pose[3:])
        T_robot_in_world = np.eye(4)
        T_robot_in_world[:3, :3] = base_R
        T_robot_in_world[:3, 3] = base_p

        # Camera (OpenCV frame) pose in world.
        T_cam_opencv_in_world = T_robot_in_world @ T_cam_in_robot
        R_opencv_in_world = T_cam_opencv_in_world[:3, :3]
        t_in_world = T_cam_opencv_in_world[:3, 3]

        # SAPIEN camera entity uses ROS convention (+X forward, +Y left,
        # +Z up); internal rendering uses OpenCV. The fixed transform
        # R_opencv_from_entity = _OPENCV_FROM_ENTITY, so the entity pose
        # in world is R_opencv_in_world @ _OPENCV_FROM_ENTITY. Verified
        # against SAPIEN's get_extrinsic_matrix() with identity pose.
        R_entity_in_world = R_opencv_in_world @ _OPENCV_FROM_ENTITY

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        fovy = 2.0 * float(np.arctan(height / (2.0 * fy)))

        camera = self.scene.add_camera(
            name=spec.get("name", "zed2"),
            width=width,
            height=height,
            fovy=fovy,
            near=near,
            far=far,
        )
        # set_perspective_parameters lets us bake in non-centered principal
        # point (cx, cy != W/2, H/2) from the real ZED factory calibration.
        camera.set_perspective_parameters(near, far, fx, fy, cx, cy, 0.0)

        pose = Pose(p=t_in_world.tolist(), q=_rot_to_quat(R_entity_in_world))
        # add_camera returns a RenderCameraComponent attached to a hidden
        # entity; move the entity so the camera sits at the desired pose.
        camera.entity.set_pose(pose)
        return camera

    def capture(self) -> dict[str, Any]:
        """Render one frame from the configured camera.

        Returns a dict with:
          rgb:         (H, W, 3) uint8, RGB
          rgba:        (H, W, 4) uint8, RGBA (as SAPIEN delivers it)
          position:    (H, W, 3) float32, per-pixel XYZ in **camera** frame, m.
                       (invalid pixels — beyond far-plane — are (0, 0, 0).)
          depth:       (H, W) float32, Z distance from camera, m.
          K:           (3, 3) float64, intrinsic matrix.
          T_cam_world: (4, 4) float64, camera (OpenCV) pose in world frame.
        """
        if self.camera is None:
            raise RuntimeError("no camera configured; add a `camera:` block to task.yaml")
        self.scene.update_render()
        self.camera.take_picture()

        rgba = self.camera.get_picture("Color")           # H x W x 4, float32 0..1
        rgba = (np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = rgba[..., :3]

        # SAPIEN's "Position" render target gives XYZ in camera frame
        # (OpenGL-style); w channel is 0 for miss, 1 for hit.
        # Convert to OpenCV camera frame (flip y, z signs) so it aligns
        # with ZED's MEASURE.XYZ convention.
        pos_gl = self.camera.get_picture("Position")      # H x W x 4, float32
        valid = pos_gl[..., 3] > 0.5
        position = np.zeros(pos_gl.shape[:2] + (3,), dtype=np.float32)
        position[..., 0] = pos_gl[..., 0]
        position[..., 1] = -pos_gl[..., 1]
        position[..., 2] = -pos_gl[..., 2]
        position[~valid] = 0.0
        depth = position[..., 2].astype(np.float32)

        K = np.array([
            [self.camera.fx, 0.0,             self.camera.cx],
            [0.0,            self.camera.fy,  self.camera.cy],
            [0.0,            0.0,             1.0],
        ], dtype=float)

        # Camera entity pose (ROS convention) in world; convert to OpenCV.
        # Inverse of the _add_camera step: R_opencv_in_world
        #   = R_entity_in_world @ _OPENCV_FROM_ENTITY.T
        pose = self.camera.entity.pose
        R_entity_in_world = _quat_to_rot(pose.q)
        R_opencv_in_world = R_entity_in_world @ _OPENCV_FROM_ENTITY.T
        T_cam_world = np.eye(4)
        T_cam_world[:3, :3] = R_opencv_in_world
        T_cam_world[:3, 3] = np.asarray(pose.p, dtype=float)

        return {
            "rgb": rgb,
            "rgba": rgba,
            "position": position,
            "depth": depth,
            "K": K,
            "T_cam_world": T_cam_world,
        }

    # ---------- convenience ----------
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.scene.step()

    def update_render(self) -> None:
        self.scene.update_render()

    def reset_manipulanda(self) -> None:
        """Put bottle + cup back at their configured starting poses."""
        for name in ("bottle", "cup"):
            spec = self.cfg[name]
            if "mesh_dir" in spec:
                getattr(self, name).entity.set_pose(Pose(p=spec["position"]))
            else:
                upright = Pose(q=[0.7071068, 0.0, 0.7071068, 0.0])
                getattr(self, name).entity.set_pose(Pose(p=spec["position"]) * upright)
