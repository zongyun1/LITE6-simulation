"""Lite6 robot wrapper for SAPIEN.

Responsibilities:
  * Load the URDF produced by scripts/fetch_assets.py.
  * Expose arm + gripper joint indices and a TCP link handle.
  * Provide set_qpos/target helpers and a tiny PD controller.
  * Optional mplib planner for cartesian moves + collision-aware planning.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import sapien
from sapien import Pose

try:  # mplib is optional; only needed for the `ik` control mode.
    import mplib
    HAVE_MPLIB = True
except ImportError:
    HAVE_MPLIB = False


class Lite6Robot:
    ARM_JOINT_HINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    GRIPPER_JOINT_HINT = "gripper"  # substring match for any gripper dof

    def __init__(self, scene: sapien.Scene, cfg: dict[str, Any], asset_root: Path):
        self.scene = scene
        self.cfg = cfg
        self.asset_root = asset_root
        self.cfg_timestep = float(cfg.get("planner_timestep", 1.0 / 50.0))

        urdf_path = (asset_root / cfg["urdf"]).resolve()
        if not urdf_path.exists():
            raise FileNotFoundError(
                f"URDF not found: {urdf_path}. Run scripts/fetch_assets.py first."
            )

        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        srdf_path = urdf_path.with_suffix(".srdf")
        srdf_arg = str(srdf_path) if srdf_path.exists() else None
        self.articulation: sapien.physx.PhysxArticulation = loader.load(
            str(urdf_path), srdf_file=srdf_arg
        )
        self.articulation.set_name("lite6")

        base_xyz = cfg["base_pose"][:3]
        base_rpy = cfg["base_pose"][3:]
        self.articulation.set_pose(Pose(p=base_xyz, q=_rpy_to_quat(*base_rpy)))

        self._joints = self.articulation.get_active_joints()
        self._links = {link.name: link for link in self.articulation.get_links()}
        self.tcp_link = self._links[cfg["tcp_link"]]

        self.arm_joint_idx = self._match_joint_indices(self.ARM_JOINT_HINTS)
        self.gripper_joint_idx = [
            i for i, j in enumerate(self._joints) if self.GRIPPER_JOINT_HINT in j.name
        ]

        # PD gains. With the default 4 ms SAPIEN timestep these are the
        # largest gains that don't blow up for the Lite6's link masses —
        # higher stiffness overshoots before PhysX integrates the damping.
        for j in self._joints:
            j.set_drive_property(stiffness=200.0, damping=40.0, force_limit=100.0)
        for i in self.gripper_joint_idx:
            self._joints[i].set_drive_property(stiffness=200.0, damping=40.0, force_limit=40.0)

        self._planner = self._make_planner() if HAVE_MPLIB else None

        # Start in home config.
        home = np.zeros(len(self._joints))
        arm_home = np.asarray(cfg["home_qpos"], dtype=float)
        for slot, val in zip(self.arm_joint_idx, arm_home):
            home[slot] = val
        self.articulation.set_qpos(home)
        self._set_drive_targets(home)

    # ---------- joint control ----------
    def _match_joint_indices(self, hints: tuple[str, ...]) -> list[int]:
        idx = []
        for hint in hints:
            for i, j in enumerate(self._joints):
                if j.name.endswith(hint):
                    idx.append(i)
                    break
            else:
                raise RuntimeError(f"joint matching '{hint}' not found in URDF")
        return idx

    def _set_drive_targets(self, qpos: np.ndarray) -> None:
        for i, j in enumerate(self._joints):
            j.set_drive_target(float(qpos[i]))

    def _current_drive_targets(self) -> np.ndarray:
        return np.array([float(j.drive_target[0]) for j in self._joints])

    def set_arm_target(self, q_arm: np.ndarray) -> None:
        current = self._current_drive_targets()
        for slot, val in zip(self.arm_joint_idx, q_arm):
            current[slot] = val
        self._set_drive_targets(current)

    def set_gripper(self, fraction: float) -> None:
        """0 = fully open, 1 = fully closed."""
        fraction = float(np.clip(fraction, 0.0, 1.0))
        current = self._current_drive_targets()
        for idx in self.gripper_joint_idx:
            j = self._joints[idx]
            low, high = j.get_limits()[0]
            current[idx] = low + fraction * (high - low)
        self._set_drive_targets(current)

    # ---------- kinematics ----------
    @property
    def tcp_pose(self) -> Pose:
        return self.tcp_link.pose

    def _make_planner(self) -> "mplib.Planner | None":
        arm_joint_names = [self._joints[i].name for i in self.arm_joint_idx]
        urdf_path = (self.asset_root / self.cfg["urdf"]).resolve()
        srdf_path = urdf_path.with_suffix(".srdf")
        try:
            return mplib.Planner(
                urdf=str(urdf_path),
                move_group=self.cfg["tcp_link"],
                srdf=str(srdf_path) if srdf_path.exists() else None,
                user_joint_names=arm_joint_names,
                joint_vel_limits=np.ones(len(arm_joint_names)) * 1.0,
                joint_acc_limits=np.ones(len(arm_joint_names)) * 1.0,
            )
        except Exception as e:
            print(f"[warn] mplib planner unavailable: {e}")
            return None

    def plan_pose(self, target: Pose) -> np.ndarray | None:
        if self._planner is None:
            return None
        import mplib
        # mplib 0.2.1 plans in the URDF root-link frame; convert world→base.
        local = self.articulation.get_pose().inv() * target
        goal = mplib.Pose(p=np.asarray(local.p, dtype=float),
                          q=np.asarray(local.q, dtype=float))
        current_q = np.asarray(self.articulation.get_qpos(), dtype=float)
        result = self._planner.plan_pose(goal, current_q, time_step=self.cfg_timestep)
        if result.get("status") != "Success":
            print(f"[plan] {result.get('status')}")
            return None
        return result["position"]  # (N, dof) trajectory


def _rpy_to_quat(r: float, p: float, y: float) -> list[float]:
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return [
        cr * cp * cy + sr * sp * sy,  # w
        sr * cp * cy - cr * sp * sy,  # x
        cr * sp * cy + sr * cp * sy,  # y
        cr * cp * sy - sr * sp * cy,  # z
    ]
