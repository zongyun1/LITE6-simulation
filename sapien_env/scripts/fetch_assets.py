"""Clone xarm_ros2 and produce a flat Lite6 URDF for SAPIEN.

The upstream xacro uses ``$(find xarm_description)`` and ``xacro.load_yaml`` —
both ROS-flavoured. We resolve this without a ROS install by:

  1. Injecting a tiny ``ament_index_python`` shim that maps package names to
     subdirectories of the cloned repo, so ``$(find pkg)`` works.
  2. Calling ``xacro`` in-process (the PyPI xacro package is importable).
  3. Rewriting ``package://pkg/`` URIs to absolute ``file://`` paths so SAPIEN's
     URDF loader can find meshes without a ROS package search path.

Re-running is cheap: the clone is cached and the URDF is regenerated
so parameter changes propagate.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
REPO = ASSETS / "xarm_ros2"
OUT_DIR = ASSETS / "lite6"
OUT_URDF = OUT_DIR / "lite6.urdf"
OUT_SRDF = OUT_DIR / "lite6.srdf"

XARM_URL = "https://github.com/xArm-Developer/xarm_ros2.git"

PACKAGE_URI = re.compile(r"package://([A-Za-z0-9_\-]+)/")


def run(cmd: list[str], **kw) -> None:
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, **kw)


def clone_xarm() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    if not REPO.exists():
        run(["git", "clone", "--depth", "1", XARM_URL, str(REPO)])
    else:
        print(f"[skip] {REPO} already present")


def _install_ament_shim() -> None:
    """Fake ``ament_index_python`` so ``$(find pkg)`` resolves inside our clone."""
    repo = REPO.resolve()

    def get_package_share_directory(pkg: str) -> str:
        candidate = repo / pkg
        if not candidate.exists():
            raise RuntimeError(
                f"ament shim: package '{pkg}' not found under {repo}"
            )
        return str(candidate)

    mod = types.ModuleType("ament_index_python")
    mod.get_package_share_directory = get_package_share_directory  # type: ignore[attr-defined]
    sub = types.ModuleType("ament_index_python.packages")
    sub.get_package_share_directory = get_package_share_directory  # type: ignore[attr-defined]
    sys.modules["ament_index_python"] = mod
    sys.modules["ament_index_python.packages"] = sub


def process_xacro(add_gripper: bool = True) -> str:
    _install_ament_shim()

    # Use xacro in-process so our shim stays in sys.modules.
    import xacro  # type: ignore

    xacro_file = REPO / "xarm_description" / "urdf" / "xarm_device.urdf.xacro"
    if not xacro_file.exists():
        raise FileNotFoundError(xacro_file)

    mappings = {
        "prefix": "",
        "hw_ns": "xarm",
        "limited": "false",
        "effort_control": "false",
        "velocity_control": "false",
        "add_gripper": "true" if add_gripper else "false",
        "add_vacuum_gripper": "false",
        "add_bio_gripper": "false",
        "dof": "6",
        "robot_type": "lite",
        "model1300": "false",
        "ros2_control_plugin": "uf_robot_hardware/UFRobotSystemHardware",
    }

    doc = xacro.process_file(str(xacro_file), mappings=mappings)
    return doc.toprettyxml(indent="  ")


def rewrite_package_uris(urdf_xml: str) -> str:
    """Replace ``package://pkg/`` with a path relative to the output URDF.

    Relative paths keep both SAPIEN's URDF loader and mplib (which string-
    concatenates the URDF directory onto mesh paths) happy.
    """
    def sub(match: re.Match) -> str:
        pkg = match.group(1)
        candidate = REPO / pkg
        if not candidate.exists():
            raise RuntimeError(
                f"could not resolve package:// URI for package '{pkg}'. "
                f"Checked {candidate}."
            )
        rel = os.path.relpath(candidate.resolve(), OUT_DIR.resolve())
        return f"{rel}/"
    return PACKAGE_URI.sub(sub, urdf_xml)


def write_urdf(urdf_xml: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_URDF.write_text(urdf_xml)
    print(f"wrote {OUT_URDF}  ({len(urdf_xml):,} bytes)")


def process_srdf(add_gripper: bool = True) -> str:
    _install_ament_shim()
    import xacro  # type: ignore

    srdf_file = REPO / "xarm_moveit_config" / "srdf" / "xarm.srdf.xacro"
    if not srdf_file.exists():
        raise FileNotFoundError(srdf_file)
    mappings = {
        "prefix": "",
        "dof": "6",
        "robot_type": "lite",
        "add_gripper": "true" if add_gripper else "false",
        "add_vacuum_gripper": "false",
        "add_bio_gripper": "false",
        "add_other_geometry": "false",
    }
    doc = xacro.process_file(str(srdf_file), mappings=mappings)
    return doc.toprettyxml(indent="  ")


def write_srdf(srdf_xml: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_SRDF.write_text(srdf_xml)
    print(f"wrote {OUT_SRDF}  ({len(srdf_xml):,} bytes)")


def main() -> None:
    clone_xarm()
    urdf = process_xacro(add_gripper=True)
    urdf = rewrite_package_uris(urdf)
    write_urdf(urdf)
    srdf = process_srdf(add_gripper=True)
    write_srdf(srdf)


if __name__ == "__main__":
    main()
