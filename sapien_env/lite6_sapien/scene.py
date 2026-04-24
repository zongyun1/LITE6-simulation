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
