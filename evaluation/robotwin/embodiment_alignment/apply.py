#!/usr/bin/env python3
"""Apply Ego2Robot cross-embodiment alignment onto the downloaded RoboTwin assets.

RoboTwin ships ARX-X5, franka-panda, piper and ur5-wsg, but their end-effector
frames, wrist-camera mounts and gripper commands are not mutually comparable, so a
policy trained on aloha-agilex cannot be evaluated on them zero-shot. This script
makes them comparable:

  1. config.yml  -- replaced with the aligned version (homestate, robot_pose,
     delta_matrix, gripper_mapping, use_child_link_pose).
  2. wrist camera -- re-parented onto the end-effector frame with one shared
     offset, so every embodiment produces the same wrist viewpoint.
  3. franka / piper -- gain a zero-length virtual link whose frame matches the
     aloha-agilex end-effector convention. ARX-X5 and ur5-wsg already agree with
     it, which is why their delta_matrix is identity.

Run from the repository root, after `python assets/_download.py` and
`python script/update_embodiment_config_path.py`:

    python embodiment_alignment/apply.py
    python embodiment_alignment/apply.py --check   # verify without writing
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / "assets" / "embodiments"

# One shared wrist-camera pose, expressed in each embodiment's end-effector frame.
WRIST_CAM_XYZ = "0.07 0.032 0.065"
WRIST_CAM_RPY = "0 0.4 0"

# rpy that rotates each end-effector frame onto the aloha-agilex convention.
EMBODIMENTS = {
    "ARX-X5": {
        "urdf": "X5A.urdf",
        "wrist_parent": "link6",
        "eef_aligned": None,
    },
    "franka-panda": {
        "urdf": "panda.urdf",
        "wrist_parent": "panda_eef_aligned",
        "eef_aligned": {"parent": "panda_hand", "rpy": "3.141593 -1.570796 0"},
    },
    "piper": {
        "urdf": "piper.urdf",
        "wrist_parent": "piper_eef_aligned",
        "eef_aligned": {"parent": "link6", "rpy": "0 -1.570796 0"},
    },
    "ur5-wsg": {
        "urdf": "ur5_wsg_gripper.urdf",
        "wrist_parent": "ee_link",
        "eef_aligned": None,
    },
}


def patch_urdf(path, spec, check):
    root = ET.parse(path).getroot()
    changes = []

    aligned = spec["eef_aligned"]
    if aligned is not None:
        link_name = spec["wrist_parent"]
        joint_name = f"{link_name}_joint"
        if root.find(f"./link[@name='{link_name}']") is None:
            ET.SubElement(root, "link", {"name": link_name})
            joint = ET.SubElement(root, "joint", {"name": joint_name, "type": "fixed"})
            ET.SubElement(joint, "parent", {"link": aligned["parent"]})
            ET.SubElement(joint, "child", {"link": link_name})
            ET.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": aligned["rpy"]})
            changes.append(f"add virtual link {link_name} under {aligned['parent']}")

    camera_joint = root.find("./joint[@name='camera_joint']")
    if camera_joint is None:
        raise SystemExit(f"{path}: no camera_joint found; asset layout changed")
    parent = camera_joint.find("parent")
    origin = camera_joint.find("origin")
    if origin is None:
        origin = ET.SubElement(camera_joint, "origin", {})
    if parent.get("link") != spec["wrist_parent"]:
        changes.append(f"wrist camera {parent.get('link')} -> {spec['wrist_parent']}")
        parent.set("link", spec["wrist_parent"])
    if (origin.get("xyz"), origin.get("rpy")) != (WRIST_CAM_XYZ, WRIST_CAM_RPY):
        changes.append("wrist camera origin -> shared offset")
        origin.set("xyz", WRIST_CAM_XYZ)
        origin.set("rpy", WRIST_CAM_RPY)

    if changes and not check:
        backup = path.with_suffix(path.suffix + ".orig")
        if not backup.exists():
            shutil.copy2(path, backup)
        ET.ElementTree(root).write(path, encoding="us-ascii", xml_declaration=True)
    return changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report without writing")
    args = ap.parse_args()

    if not ASSETS.is_dir():
        raise SystemExit(f"{ASSETS} not found; run `python assets/_download.py` first")

    pending = 0
    for name, spec in EMBODIMENTS.items():
        target = ASSETS / name
        if not target.is_dir():
            raise SystemExit(f"{target} not found; incomplete asset download")
        print(f"[{name}]")

        src_cfg = ROOT / name / "config.yml"
        dst_cfg = target / "config.yml"
        if dst_cfg.read_bytes() != src_cfg.read_bytes():
            pending += 1
            print("  ~ config.yml -> aligned version")
            if not args.check:
                backup = dst_cfg.with_suffix(".yml.orig")
                if not backup.exists():
                    shutil.copy2(dst_cfg, backup)
                shutil.copy2(src_cfg, dst_cfg)
        else:
            print("  = config.yml already aligned")

        changes = patch_urdf(target / spec["urdf"], spec, args.check)
        pending += len(changes)
        for c in changes:
            print(f"  ~ {c}")
        if not changes:
            print(f"  = {spec['urdf']} already aligned")

    if args.check and pending:
        print(f"\n{pending} change(s) pending; rerun without --check to apply")
        sys.exit(1)
    print("\nAlignment applied." if pending else "\nNothing to do.")


if __name__ == "__main__":
    main()
