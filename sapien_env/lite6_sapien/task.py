"""Grasp-and-pour task state machine for the Lite6 in SAPIEN."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import transforms3d as t3d
from sapien import Pose

from .robot import Lite6Robot
from .scene import PourScene


@dataclass
class Step:
    name: str
    action: Callable[[], bool]


class GraspPourTask:
    def __init__(self, scene: PourScene, robot: Lite6Robot):
        self.scene = scene
        self.robot = robot
        self.task_cfg = scene.cfg["task"]
        self.dt = scene.cfg["sim"]["timestep"]

    # ---------- pose builders ----------
    @staticmethod
    def _quat_wxyz(rpy: tuple[float, float, float]) -> list[float]:
        return list(t3d.euler.euler2quat(*rpy, axes="sxyz"))

    def _down_quat(self, roll: float = 0.0) -> list[float]:
        """TCP pointing down (world -z) with optional roll about TCP x-axis.

        Lite6 home TCP orientation is rpy=(pi, 0, 0). Adding roll shifts the
        grip about the TCP x-axis, which is the intuitive 'tilt the bottle'
        rotation.
        """
        return self._quat_wxyz((np.pi + roll, 0.0, 0.0))

    def _bottle_pose(self, dz: float = 0.0, roll: float = 0.0) -> Pose:
        b = self.scene.cfg["bottle"]["position"]
        return Pose(p=[b[0], b[1], b[2] + dz], q=self._down_quat(roll))

    def _cup_pose(self, dz: float = 0.0, roll: float = 0.0) -> Pose:
        c = self.scene.cfg["cup"]["position"]
        return Pose(p=[c[0], c[1], c[2] + dz], q=self._down_quat(roll))

    # ---------- primitives ----------
    def _settle(self, seconds: float) -> bool:
        n = max(1, int(seconds / self.dt))
        for _ in range(n):
            self.scene.step()
        return True

    def _move_to(self, target: Pose, label: str, hold_s: float = 0.5,
                 waypoint_steps: int = 4) -> bool:
        qpath = self.robot.plan_pose(target)
        if qpath is None:
            print(f"[{label}] plan failed")
            return False
        # qpath is (N, arm_dof). Replay each waypoint for `waypoint_steps`
        # physics ticks so the PD controller has time to converge.
        for q in qpath:
            self.robot.set_arm_target(np.asarray(q).reshape(-1))
            self.scene.step(waypoint_steps)
        self._settle(hold_s)
        return True

    def _open_gripper(self) -> bool:
        self.robot.set_gripper(0.0)
        return self._settle(0.6)

    def _close_gripper(self) -> bool:
        self.robot.set_gripper(1.0)
        return self._settle(0.8)

    # ---------- state machine ----------
    def build(self) -> Sequence[Step]:
        T = self.task_cfg
        return [
            Step("open",      self._open_gripper),
            Step("pre_grasp", lambda: self._move_to(self._bottle_pose(T["approach_clearance"]), "pre_grasp")),
            Step("grasp",     lambda: self._move_to(self._bottle_pose(0.0), "grasp")),
            Step("close",     self._close_gripper),
            Step("lift",      lambda: self._move_to(self._bottle_pose(T["lift_clearance"]), "lift")),
            Step("pre_pour",  lambda: self._move_to(self._cup_pose(T["pour_clearance"]), "pre_pour")),
            Step("pour",      lambda: self._move_to(self._cup_pose(T["pour_clearance"], roll=T["pour_tilt_rad"]), "pour")),
            Step("dwell",     lambda: self._settle(T["pour_dwell_s"])),
            Step("un_pour",   lambda: self._move_to(self._cup_pose(T["pour_clearance"]), "un_pour")),
            Step("place",    lambda: self._move_to(self._bottle_pose(0.0), "place")),
            Step("release",   self._open_gripper),
            Step("retreat",   lambda: self._move_to(self._bottle_pose(T["approach_clearance"]), "retreat")),
        ]

    def run(self) -> None:
        for step in self.build():
            print(f"[step] {step.name}")
            ok = step.action()
            if not ok:
                print(f"[abort] step {step.name} failed")
                return
        print("done.")
