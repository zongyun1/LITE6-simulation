# LITE6 Simulation — Grasp-and-Pour

Simulated UFACTORY Lite6 manipulator performing a grasp-and-pour-water task.
Two parallel sim tracks live in this repo:

| backend        | directory     | use it for                                     |
|----------------|---------------|------------------------------------------------|
| **SAPIEN**     | `sapien_env/` | fast Python-only iteration, RL, headless runs |
| ROS 2 + Gazebo | `lite6_ws/`   | controller stack parity with the real robot   |

Both load the same URDF from upstream
[`xarm_ros2`](https://github.com/xArm-Developer/xarm_ros2).

The SAPIEN track is the one that currently runs end-to-end. The ROS 2 + Gazebo
track is scaffolding for future integration with the real robot.

---

## SAPIEN track

### What the demo does

The Lite6 is mounted on a 1.6 × 1.2 m wooden table with four legs. A blue
cylindrical bottle and a RoboTwin2.0 mesh cup (object `021_cup`) sit on the
table within the arm's reach. The state machine in `lite6_sapien/task.py`
drives the arm through:

```
open → pre_grasp → grasp → close → lift →
pre_pour → pour → dwell → un_pour → place → release → retreat
```

Motion plans are produced by [`mplib`](https://github.com/haosulab/MPlib) and
replayed through a PD controller at 250 Hz.

### Install

Requires Ubuntu 24.04 (or similar) with `python3.12`, Vulkan, and X11/GL libs.

```bash
cd sapien_env
bash install.sh                       # creates .venv, installs sapien + deps
source .venv/bin/activate
python scripts/fetch_assets.py        # clones xarm_ros2, generates assets/lite6/lite6.urdf
```

`install.sh` will `sudo apt install` the Vulkan and X11 libraries SAPIEN's
renderer needs if any are missing.

### Run

```bash
source sapien_env/.venv/bin/activate
cd sapien_env
python scripts/run_viewer.py   # static scene inspection
python scripts/run_task.py     # full grasp-pour state machine in the viewer
```

For headless runs, set `sim.viewer: false` in `configs/task.yaml`.

### Layout

```
sapien_env/
  lite6_sapien/
    scene.py        # legged table, bottle, mesh cup, ground, lighting
    robot.py        # URDF loader, PD controller, mplib planner (world→base frame)
    task.py         # grasp → lift → pour → place state machine
  scripts/
    fetch_assets.py # xacro → URDF + mesh resolution
    run_viewer.py
    run_task.py
  configs/task.yaml # table, robot, object poses, pour tilt, gains
  assets/
    lite6/          # generated URDF + SRDF (committed)
    xarm_ros2/      # cloned by fetch_assets.py (gitignored)
```

### Configuring the scene

`configs/task.yaml` is the single knob:

- `table.top_size / top_z / top_center_xy` — table dimensions and placement.
- `table.leg_size / leg_inset` — leg cross-section and offset from the edge.
- `robot.base_pose` — where the arm is mounted (default: on top of the table).
- `cup.mesh_dir / variant` — which RoboTwin2.0 object to use (variant 0-12 for
  021_cup).
- `bottle.*` — dimensions, mass, colour of the procedural cylinder bottle.
- `task.*` — approach / lift / pour clearances, pour tilt (rad), dwell time.

The cup entry supports either a procedural cylinder (give `radius`, `height`)
or a mesh loaded from an objects folder (give `mesh_dir`, `variant`).

### Mesh objects

`objects/021_cup/` is a RoboTwin2.0 asset pack — visual + collision GLB
meshes plus per-variant `model_data{N}.json` (scale, extents, contact points).
`scene.py::_add_mesh_object` loads it, scales per the JSON, and rotates the
mesh's Y-up frame into SAPIEN's Z-up world frame.

Only `021_cup` is tracked here; the full 120+ object pack is large and lives
upstream at
[RoboTwin2.0 on ModelScope](https://www.modelscope.cn/) — see
`objects/README.md` for the download path.

---

## ROS 2 + Gazebo track (scaffold)

- **OS:** Ubuntu 24.04 (Noble)
- **ROS 2:** Jazzy Jalisco
- **Planner:** MoveIt 2
- **Simulator:** Gazebo Harmonic + `ros_gz`

```bash
bash scripts/install_ros2_jazzy.sh       # idempotent ROS 2 install
bash scripts/bootstrap_workspace.sh      # vcs import + rosdep
cd lite6_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch lite6_pour lite6_sim.launch.py
ros2 launch lite6_pour grasp_pour_demo.launch.py
```

This track is not yet feature-complete; the SAPIEN track is the reference
implementation of the task.

---

## Reference

- Upstream URDF:
  https://github.com/xArm-Developer/xarm_ros2/blob/master/xarm_description/urdf/lite6/lite6.urdf.xacro
- SAPIEN: https://sapien.ucsd.edu/
- MPlib: https://github.com/haosulab/MPlib
- RoboTwin2.0 object pack: https://www.modelscope.cn/
