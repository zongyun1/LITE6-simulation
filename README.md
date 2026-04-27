# LITE6 Simulation — Vision-Guided Pick & Pour

Simulated UFACTORY Lite6 manipulator picking up a mug by its handle (via
Grounding-style vision) and pouring into a target cup. Two parallel sim
tracks live in this repo:

| backend        | directory     | use it for                                     |
|----------------|---------------|------------------------------------------------|
| **SAPIEN**     | `sapien_env/` | the reference implementation (vision + IK)    |
| ROS 2 + Gazebo | `lite6_ws/`   | scaffold for future real-robot integration    |

---

## SAPIEN track

### What's here

- A 6-DoF Lite6 arm with a synthetic 1-DoF parallel-jaw gripper, mounted on
  a wooden table with a RoboTwin2.0 mug (`039_mug`) within reach.
- A ZED-2 camera (real-robot calibration) renders the scene each frame.
- The vision pipeline finds the mug handle from a single RGB-D capture using
  HuggingFace SAM (with a symmetry-derived seed point) — no privileged poses.
- A Pinocchio CLIK IK driver executes the pick + pour plan; SAPIEN PD
  controllers track joint targets at 250 Hz.

### Install

Ubuntu 24.04 (or similar) with `python3.12`, Vulkan, X11/GL, and an NVIDIA
GPU for SAM inference (CPU works but is slow).

```bash
cd sapien_env
bash install.sh                 # creates .venv, installs sapien + torch + sam deps
source .venv/bin/activate
```

`install.sh` apt-installs Vulkan + X libs only if missing. The lite6 URDF
and arm meshes are committed under `assets/lite6/`; nothing to fetch.

### Run

```bash
source sapien_env/.venv/bin/activate
cd sapien_env

python scripts/run_viewer.py            # static scene inspection
python scripts/run_camera.py            # snap one ZED-2 frame to out/
python scripts/run_gripper.py           # 4 open/close cycles (sanity check)
python scripts/run_demo.py              # keyboard teleop (IJKL / UN / OM / CV)
python scripts/pick_mug_handle.py       # vision-only handle grasp + lift
python scripts/pour_into_cup.py         # full pipeline: grasp + transport + pour
```

All scripts that move the arm record an mp4 to `recordings/`.

For headless, set `sim.viewer: false` in `configs/task.yaml`.

### Layout

```
sapien_env/
  lite6_sapien/
    scene.py                # table, mug, ZED-2 camera, lighting
    robot.py                # URDF loader, PD controller, gripper
  scripts/
    run_viewer.py           # static viewer
    run_camera.py           # ZED snapshot
    run_gripper.py          # gripper open/close demo
    run_demo.py             # keyboard teleop with mp4 recording
    pick_mug_handle.py      # SAM-with-point handle grasp
    pour_into_cup.py        # vision -> grasp -> pour pipeline
  configs/task.yaml         # table, robot, mug spawn, camera intrinsics+extrinsic
  assets/lite6/
    lite6.urdf              # arm + synthetic gripper, self-contained
    visual/*.stl            # arm meshes (link_base..link6, from xarm_ros2)
  recordings/               # mp4 + overlay PNGs (output)
```

### Configuring the scene

`configs/task.yaml` is the single knob:

- `table.*` — top dimensions, height, leg cross-section.
- `robot.base_pose` — where the arm is mounted on the table.
- `robot.home_qpos` — 6-vector arm home configuration.
- `cup.mesh_dir / variant` — RoboTwin2.0 mesh to spawn as the mug.
- `bottle.*` — only used by legacy demos; can be ignored.
- `camera.*` — ZED-2 intrinsics + 4x4 extrinsic_in_robot.

### Mesh objects

The mug + receiving cup come from the RoboTwin2.0 pack under `objects/`.
Only `021_cup` and `039_mug` need to be present locally; the full pack is
hosted upstream at [RoboTwin2.0 on ModelScope](https://www.modelscope.cn/).

### Vision pipeline

`pick_mug_handle.py` (and `pour_into_cup.py`):

1. Capture rgb + per-pixel world XYZ from the ZED-2.
2. Mask above-table pixels; find a single seed pixel by taking the median
   of the 90th-percentile-distance outliers from the body centroid (the
   handle protrudes farthest from the body in image space).
3. Prompt SAM (`facebook/sam-vit-base`) with that one point. Pick the
   smallest of SAM's three multi-mask outputs to skip the whole-mug
   segmentation and get just the handle.
4. Average the masked pixels' world XYZ → handle position (~1 cm error).

### Grasp + pour geometry

The gripper holds the handle bar with a side-pinch:
- TCP forward (gripper +Z) → world -Y (approach from +Y of the mug).
- Finger slide axis (gripper +Y) → world +X (perpendicular to bar).
- Quaternion: `(0.5, 0.5, 0.5, -0.5)` — 120° about (1, 1, -1)/√3.

After lift, the gripper moves above the receiving cup and rotates 97°
about world -Y to tip the mug toward +X.

---

## ROS 2 + Gazebo track (scaffold)

Untouched scaffold for future real-robot integration. See `lite6_ws/`.

---

## Reference

- SAPIEN: https://sapien.ucsd.edu/
- Pinocchio: https://stack-of-tasks.github.io/pinocchio/
- HuggingFace SAM: https://huggingface.co/facebook/sam-vit-base
- RoboTwin2.0 object pack: https://www.modelscope.cn/
