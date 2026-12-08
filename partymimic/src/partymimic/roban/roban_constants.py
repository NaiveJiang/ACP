"""Roban S17 with the 21-DoF BlinkMimic model and PartyMimic task configuration."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.robot import MotionArrays, RobotSpec

from .actuator import RobanActuatorCfg
from .roban_asset import ROBAN_XML

PACKAGE = Path(__file__).resolve().parent
CONTROL = json.loads((PACKAGE / "control.json").read_text())
JOINT_NAMES = tuple(CONTROL["joint_names"])
DEFAULT_JOINT_POS = dict(zip(JOINT_NAMES, CONTROL["default_joint_pos"], strict=True))
FOOT_BODIES = tuple(CONTROL["foot_links"])
HAND_BODIES = ("l_handball", "r_handball")
TRACKED_BODIES = (
    "base_link", "leg_l2_link", "leg_l4_link", FOOT_BODIES[0],
    "leg_r2_link", "leg_r4_link", FOOT_BODIES[1], "waist_yaw_link",
    "zarm_l2_link", "zarm_l4_link", HAND_BODIES[0],
    "zarm_r2_link", "zarm_r4_link", HAND_BODIES[1], "head_yaw",
)


def _load_motion(path: str) -> MotionArrays:
    with np.load(path) as clip:
        if "clip_lengths" in clip and len(np.atleast_1d(clip["clip_lengths"])) != 1:
            raise ValueError(f"{path}: split the packed reference into one NPZ per clip")
        joints = clip["joint_pos"]
        if joints.ndim != 2 or len(joints) < 2:
            raise ValueError(f"{path}: joint_pos must contain at least two frames")
        if joints.shape[1] == 7 + len(JOINT_NAMES) and "joint_names" in clip:
            # FRAx S17 files store the free-root pose in the first seven columns.
            root_pos, root_quat, joints = joints[:, :3], joints[:, 3:7], joints[:, 7:]
        elif joints.shape[1] == len(JOINT_NAMES):
            root = clip["body_names"].astype(str).tolist().index("base_link") if "body_names" in clip else 0
            root_pos, root_quat = clip["body_pos_w"][:, root], clip["body_quat_w"][:, root]
        else:
            raise ValueError(f"{path}: expected 21 joint columns or a named 28-column FRAx pose")
        if "joint_names" in clip:
            names = clip["joint_names"].astype(str).tolist()
            if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
                raise ValueError(f"{path}: joint_names must contain all 21 Roban S17 joints")
            joints = joints[:, [names.index(name) for name in JOINT_NAMES]]
        fps = float(clip["fps"].item())
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: fps must be finite and positive")
    if root_pos.shape != (len(joints), 3) or root_quat.shape != (len(joints), 4):
        raise ValueError(f"{path}: root pose and joint positions must have the same frame count")
    return root_pos, root_quat, joints, fps


def _simulation_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROBAN_XML))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


def get_robot_cfg() -> EntityCfg:
    actuator = RobanActuatorCfg(target_names_expr=JOINT_NAMES, **CONTROL["actuator"])
    return EntityCfg(
        # The lowest convex-sole vertex is at -0.77390 m relative to the base in the nominal pose.
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.774), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
        spec_fn=_simulation_spec,
        articulation=EntityArticulationInfoCfg(actuators=(actuator,), soft_joint_pos_limit_factor=0.9),
    )


SPEC = RobotSpec(
    name="roban",
    mjcf_path=str(ROBAN_XML),
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale=dict(zip(JOINT_NAMES, CONTROL["action_scale"], strict=True)),
    com_body="base_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    motion_dir="data/roban_motions",
    motion_glob="**/*.npz",
    load_motion=_load_motion,
    njmax=1000,
    nconmax=256,
    decimation=CONTROL["decimation"],
    mirror_partner=(JOINT_NAMES[0], *JOINT_NAMES[7:13], *JOINT_NAMES[1:7], *JOINT_NAMES[17:21], *JOINT_NAMES[13:17]),
    mirror_sign=(-1., *(-1., -1., -1., 1., 1., -1.) * 2, *(1., -1., -1., 1.) * 2),
    keypoint_bodies=("base_link", "head_yaw", *HAND_BODIES, *FOOT_BODIES),
    leg_joints=JOINT_NAMES[1:13],
)
