# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build the position-actuated MJCF for the Booster comparison task."""

import argparse
import csv
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import numpy as np
from motrix_envs.locomotion.wbt.k1_actuators import motor_parameters
from motrix_robots.booster import BoosterK1

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def apply_k1_livery(root: ET.Element):
    """Copy MotrixLab's visual-only K1 geoms onto the corresponding new links."""
    original = ET.parse(BoosterK1().model.file)
    assets = root.find("asset")
    for material in original.findall("./asset/material"):
        if material.get("name", "").startswith("k1_"):
            assets.append(deepcopy(material))

    aliases = {
        "aahead_pitch": "head_pitch",
        "aaleft_shoulder_pitch": "aleft_shoulder_pitch",
        "aaright_shoulder_pitch": "aright_shoulder_pitch",
    }
    original_bodies = {
        joint.attrib["name"].lower(): body
        for body in original.findall(".//worldbody//body")
        for joint in body.findall("joint")
    }
    original_bodies["world_joint"] = original.find("./worldbody/body[@name='Trunk']")
    for body in root.findall(".//worldbody//body"):
        joint = body.find("joint")
        if joint is None:
            continue
        name = joint.attrib["name"].lower()
        if joint.get("type") == "free":
            name = "world_joint"
        else:
            name = name.removesuffix("_joint")
        original_body = original_bodies[aliases.get(name, name)]
        for geom in body.findall("geom"):
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                body.remove(geom)
            else:
                # Keep the contact shape and hide the duplicate surface in the viewer.
                geom.set("rgba", "0 0 0 0")
        for geom in original_body.findall("geom[@class='visual']"):
            visual = deepcopy(geom)
            visual.attrib.pop("class")
            visual.attrib.update(contype="0", conaffinity="0", group="1", density="0")
            body.append(visual)


def prepare(source: Path, urdf: Path, output: Path):
    tree = ET.parse(source)
    root = tree.getroot()
    compiler = root.find("compiler")
    compiler.set(
        "meshdir", str((source.parent / compiler.get("meshdir", "")).resolve())
    )
    option = root.find("option")
    if option is not None:
        option.attrib.pop("impratio", None)
        option.attrib.pop("solver", None)
        option.set("timestep", "0.005")
    # The retarget asset uses a 1 ms contact time constant with 1 ms stepping.
    # At WBT's 5 ms step it causes large constraint velocity spikes in MotrixSim.
    root.find("default/geom").set("solref", "0.015 1")
    world = root.find("worldbody")
    for element in list(world):
        if element.tag in {"geom", "light"}:
            world.remove(element)
    actuators = root.find("actuator")
    if any(element.tag != "motor" for element in actuators):
        raise ValueError("Supply the original retarget MJCF with motor actuators.")
    for actuator in actuators:
        name = actuator.attrib["joint"]
        inertia, kp, kd, torque = motor_parameters(name)
        joint = root.find(f".//worldbody//joint[@name='{name}']")
        joint.set("armature", str(inertia))
        joint.set("damping", "0")
        joint.set("frictionloss", "0")
        actuator.tag = "position"
        actuator.attrib.pop("ctrlrange", None)
        actuator.set("gear", "1")
        actuator.set("forcerange", f"{-torque} {torque}")
        actuator.set("inheritrange", "1")
        actuator.set("kp", str(kp))
        actuator.set("kv", str(kd))

    official = ET.parse(urdf)
    for name in FEET:
        body = world.find(f".//body[@name='{name}']")
        collisions = official.findall(f"./link[@name='{name}']/collision")
        if len(collisions) != 1:
            raise ValueError(f"Expected one official foot collision on {name}.")
        collision = collisions[0]
        origin = collision.find("origin")
        if origin is not None and any(
            float(x) for x in origin.get("rpy", "0 0 0").split()
        ):
            raise ValueError(f"Unexpected rotated official foot collision on {name}.")
        mesh = collision.find("geometry/mesh")
        file = (urdf.parent / mesh.attrib["filename"]).resolve(strict=True)
        mesh_name = f"{name}_official_collision"
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name=mesh_name,
            file=str(file),
            scale=mesh.get("scale", "1 1 1"),
        )
        for geom in list(body.findall("geom")):
            if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
                body.remove(geom)
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=mesh_name,
            density="0",
            pos="0 0 0" if origin is None else origin.get("xyz", "0 0 0"),
            group="3",
            rgba="0 0 0 0",
        )

    for i, geom in enumerate(world.findall(".//geom")):
        if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
            geom.set("name", f"k1_collision_{i}")
            geom.set("priority", "2")
            geom.set("friction", "1 0.005 0.0001")
    apply_k1_livery(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="unicode")


def prepare_urdf(source: Path, output: Path):
    """Keep the URDF geometry and give collisions stable names for runtime overrides."""
    tree = ET.parse(source)
    for i, geom in enumerate(tree.findall("./link/collision")):
        geom.set("name", f"k1_collision_{i}")
    for mesh in tree.findall(".//mesh"):
        mesh.set(
            "filename",
            str((source.parent / mesh.attrib["filename"]).resolve(strict=True)),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="unicode")


def prepare_clip(source: Path, output: Path, clip_id: str):
    from motrix_envs.motion.schema import REQUIRED_FIELDS, SCHEMA_VERSION

    with np.load(source, allow_pickle=False) as motion:
        if motion["ext_body_quat_w_convention"].item() != "wxyz":
            raise ValueError(f"{source}: expected wxyz source quaternions")
        fps = motion["fps"].item()
        if not float(fps).is_integer() or fps <= 0:
            raise ValueError(f"{source}: MotrixLab v1 requires a positive integer FPS")
        fields = {
            key: motion[key].astype(np.float32)
            if motion[key].dtype.kind == "f"
            else motion[key]
            for key in REQUIRED_FIELDS
            if key not in {"schema_version", "num_frames", "fps"}
        }
        fields["body_quat_w"] = fields["body_quat_w"][..., [1, 2, 3, 0]]
    # Match the native WBT control rate while retaining source timestamps.
    target_fps = 50
    count = (len(fields["joint_pos"]) - 1) * target_fps // int(fps) + 1
    sample = np.arange(count) * fps / target_fps
    left = sample.astype(np.int64)
    right = np.minimum(left + 1, len(fields["joint_pos"]) - 1)
    alpha = (sample - left).astype(np.float32)
    from motrix_envs.motion.converters.lafan_converter import _slerp

    for key, values in fields.items():
        if values.dtype.kind != "f":
            continue
        fraction = alpha.reshape((-1,) + (1,) * (values.ndim - 1))
        if key == "body_quat_w":
            shape = (count * values.shape[1], 4)
            blend = np.broadcast_to(fraction, (count, values.shape[1], 1)).reshape(-1)
            fields[key] = (
                _slerp(values[left].reshape(shape), values[right].reshape(shape), blend)
                .reshape(count, values.shape[1], 4)
                .astype(np.float32)
            )
        else:
            fields[key] = values[left] * (1 - fraction) + values[right] * fraction

    np.savez_compressed(
        output,
        schema_version=SCHEMA_VERSION,
        fps=target_fps,
        num_frames=len(fields["joint_pos"]),
        root_body_name="trunk",
        reference_body_name="trunk",
        clip_name=clip_id,
        **fields,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf", type=Path)
    parser.add_argument("--direct-urdf", action="store_true")
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True, metavar="ID")
    args = parser.parse_args()
    with (args.dataset / "summary.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        accepted = {
            r["id"]: r["npz"]
            for r in csv.DictReader(handle)
            if r["delivery_status"] in {"PASS", "USER_ACCEPTED"}
        }
    for clip in args.clips:
        if clip not in accepted:
            parser.error(f"Unknown or unaccepted clip: {clip}")
    motions = args.output / "motions"
    extra = {p.stem for p in motions.glob("*.npz")} - set(args.clips)
    if extra:
        parser.error(
            f"Output contains other clips: {', '.join(sorted(extra))}. Use a fresh directory."
        )
    if args.direct_urdf:
        prepare_urdf(args.urdf, args.output / "robot.urdf")
    else:
        if args.mjcf is None:
            parser.error("--mjcf is required unless --direct-urdf is set")
        prepare(args.mjcf, args.urdf, args.output / "robot.xml")
    motions.mkdir(exist_ok=True)
    for clip in args.clips:
        prepare_clip(args.dataset / accepted[clip], motions / f"{clip}.npz", clip)


if __name__ == "__main__":
    main()
