"""Grasp-and-pour demo for the Lite6.

State machine:
    home -> pre_grasp -> grasp (close gripper) -> lift
         -> pre_pour -> pour (tilt) -> un_pour -> place -> home

MoveIt 2 Python API (``moveit_py``) drives the arm; gripper is actuated via
the standard controller action published by xarm_moveit_config.
Object poses come from ``config/task.yaml``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from rclpy.node import Node
from rclpy.parameter import Parameter

try:
    from moveit.planning import MoveItPy
    from moveit.core.robot_state import RobotState
    HAVE_MOVEIT = True
except ImportError:  # pragma: no cover - moveit_py only present at runtime
    HAVE_MOVEIT = False


@dataclass
class Point3:
    x: float
    y: float
    z: float


@dataclass
class TaskParams:
    planning_group: str
    gripper_group: str
    planning_frame: str
    bottle: Point3
    bottle_grasp_height: float
    bottle_approach_clearance: float
    cup: Point3
    pour_clearance: float
    pour_tilt_rad: float
    pour_dwell_s: float
    velocity_scaling: float
    acceleration_scaling: float
    planner_id: str
    planning_time_s: float


def _euler_to_quat(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class GraspPourDemo(Node):
    def __init__(self) -> None:
        super().__init__('grasp_pour_demo', automatically_declare_parameters_from_overrides=True)
        self.params = self._load_params()

        if not HAVE_MOVEIT:
            self.get_logger().error(
                "moveit_py not importable. Install ros-jazzy-moveit-py and source the workspace."
            )
            return

        self._moveit = MoveItPy(node_name='grasp_pour_demo_moveit')
        self._arm = self._moveit.get_planning_component(self.params.planning_group)
        self._gripper = self._moveit.get_planning_component(self.params.gripper_group)
        self.get_logger().info("MoveItPy ready; starting state machine.")

    def _load_params(self) -> TaskParams:
        g = lambda n, d=None: self.get_parameter_or(n, Parameter(n, value=d)).value
        return TaskParams(
            planning_group=g('planning_group', 'lite6'),
            gripper_group=g('gripper_group', 'lite6_gripper'),
            planning_frame=g('planning_frame', 'link_base'),
            bottle=Point3(g('bottle.x', 0.30), g('bottle.y', 0.10), g('bottle.z', 0.10)),
            bottle_grasp_height=g('bottle.grasp_height', 0.14),
            bottle_approach_clearance=g('bottle.approach_clearance', 0.08),
            cup=Point3(g('cup.x', 0.30), g('cup.y', -0.15), g('cup.z', 0.08)),
            pour_clearance=g('cup.pour_clearance', 0.15),
            pour_tilt_rad=g('cup.pour_tilt_rad', 1.2),
            pour_dwell_s=g('cup.pour_dwell_s', 2.0),
            velocity_scaling=g('velocity_scaling', 0.2),
            acceleration_scaling=g('acceleration_scaling', 0.2),
            planner_id=g('planner_id', 'RRTConnectkConfigDefault'),
            planning_time_s=g('planning_time_s', 5.0),
        )

    # ---------- motion primitives ----------
    def _plan_and_execute(self, component, name: str) -> bool:
        plan_result = component.plan()
        if not plan_result:
            self.get_logger().error(f"planning failed for {name}")
            return False
        self._moveit.execute(plan_result.trajectory, controllers=[])
        self.get_logger().info(f"executed {name}")
        return True

    def _goto_pose(self, label: str, pose: Pose) -> bool:
        stamped = PoseStamped()
        stamped.header.frame_id = self.params.planning_frame
        stamped.pose = pose
        self._arm.set_start_state_to_current_state()
        self._arm.set_goal_state(pose_stamped_msg=stamped, pose_link='link_tcp')
        return self._plan_and_execute(self._arm, label)

    def _goto_named(self, label: str, name: str) -> bool:
        self._arm.set_start_state_to_current_state()
        self._arm.set_goal_state(configuration_name=name)
        return self._plan_and_execute(self._arm, f"{label}:{name}")

    def _set_gripper(self, label: str, configuration: str) -> bool:
        self._gripper.set_start_state_to_current_state()
        self._gripper.set_goal_state(configuration_name=configuration)
        return self._plan_and_execute(self._gripper, f"gripper:{label}")

    # ---------- pose builders ----------
    def _grasp_pose(self, lift: float = 0.0) -> Pose:
        p = Pose()
        p.position.x = self.params.bottle.x
        p.position.y = self.params.bottle.y
        p.position.z = self.params.bottle.z + self.params.bottle_grasp_height + lift
        # TCP pointing down: pitch = +pi/2 in base frame.
        qx, qy, qz, qw = _euler_to_quat(0.0, math.pi / 2, 0.0)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
        return p

    def _pour_pose(self, tilt: float) -> Pose:
        p = Pose()
        p.position.x = self.params.cup.x
        p.position.y = self.params.cup.y
        p.position.z = self.params.cup.z + self.params.pour_clearance
        qx, qy, qz, qw = _euler_to_quat(tilt, math.pi / 2, 0.0)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
        return p

    # ---------- state machine ----------
    def run(self) -> None:
        if not HAVE_MOVEIT:
            return
        steps = [
            ("home",      lambda: self._goto_named("home", "home")),
            ("open",      lambda: self._set_gripper("open", "open")),
            ("pre_grasp", lambda: self._goto_pose("pre_grasp", self._grasp_pose(lift=self.params.bottle_approach_clearance))),
            ("grasp",     lambda: self._goto_pose("grasp", self._grasp_pose())),
            ("close",     lambda: self._set_gripper("close", "close")),
            ("lift",      lambda: self._goto_pose("lift", self._grasp_pose(lift=self.params.bottle_approach_clearance + 0.05))),
            ("pre_pour",  lambda: self._goto_pose("pre_pour", self._pour_pose(0.0))),
            ("pour",      lambda: self._goto_pose("pour", self._pour_pose(self.params.pour_tilt_rad))),
            ("dwell",     lambda: (time.sleep(self.params.pour_dwell_s), True)[1]),
            ("un_pour",   lambda: self._goto_pose("un_pour", self._pour_pose(0.0))),
            ("place",     lambda: self._goto_pose("place", self._grasp_pose())),
            ("release",   lambda: self._set_gripper("release", "open")),
            ("retreat",   lambda: self._goto_pose("retreat", self._grasp_pose(lift=self.params.bottle_approach_clearance))),
            ("home_end",  lambda: self._goto_named("home_end", "home")),
        ]
        for name, fn in steps:
            self.get_logger().info(f"[step] {name}")
            ok = fn()
            if not ok:
                self.get_logger().error(f"aborting at {name}")
                return
        self.get_logger().info("grasp-and-pour complete.")


def main() -> None:
    rclpy.init()
    node = GraspPourDemo()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
