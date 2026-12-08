"""RP1 with DH116S hands (rp1_dh116s_description): ``rp1``'s body, actuators, standing pose and tracked bodies on
``assets/rp1_dh116s/mjcf/rp1_dh116s.xml``: the URDF's inertials (41.0 kg
against rp1_28dof's 40.7), and per hand a wrist capsule, a palm box and a capsule per finger link in place of the wrist
stump capsule. The fingers are fixed in the open pose (no joints; the deployed hands are driven by their own grasp
command, not by the policy), and the hands collide with the world only (neither hand nor the body).
"""

from __future__ import annotations

import dataclasses
import os

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.rp1 import rp1_constants as rp1

MJCF_PATH = os.path.join(rp1.REPO, "assets", "rp1_dh116s", "mjcf", "rp1_dh116s.xml")


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    for act in list(spec.actuators):  # the position actuators come from the EntityCfg
        spec.delete(act)
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.frictionloss = rp1.JOINT_FRICTIONLOSS
    return spec


def get_robot_cfg() -> EntityCfg:
    acts = tuple(
        BuiltinPositionActuatorCfg(target_names_expr=(pat,), stiffness=kp, damping=kd, effort_limit=eff, armature=arm)
        for pat, kp, kd, eff, arm in rp1.ACTUATORS
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.78), joint_pos=rp1.DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=0.9),
    )


_M = mujoco.MjModel.from_xml_path(MJCF_PATH)
assert rp1._joint_names(_M) == rp1.JOINT_NAMES

# the hands' 36 collision primitives: up to ~590 constraint rows per world at the training resets (rp1's 500 overflow)
SPEC = dataclasses.replace(rp1.SPEC, name="rp1h", mjcf_path=MJCF_PATH, robot_cfg=get_robot_cfg,
                           mirror_sign=rp1.mirror_signs(_M, rp1.JOINT_NAMES), njmax=900, nconmax=192)
