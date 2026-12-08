"""Roban torque-controlled PD with measured motor limits and parallel ankles."""

import re
from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import Actuator, ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.utils.spec import create_motor_actuator

from .ankle import RobanAnkleTransmission
from .torque_curves import (
    ROBAN_S22_ANKLE_MOTOR_CURVE,
    ROBAN_S22_ANKLE_MOTOR_TORQUE_LIMIT,
    ROBAN_S22_TORQUE_SPEED_CURVES,
)


def _curve(speed: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    upper = torch.searchsorted(points[:, 0].contiguous(), speed.contiguous())
    upper = upper.clamp(1, len(points) - 1)
    lo, hi = points[upper - 1], points[upper]
    blend = ((speed - lo[..., 0]) / (hi[..., 0] - lo[..., 0])).clamp(0, 1)
    return lo[..., 1] + blend * (hi[..., 1] - lo[..., 1])


def _clip(torque, velocity, peak, drive):
    drive = torch.minimum(drive, peak)
    maximum = torch.where(velocity >= 0, drive, peak)
    minimum = torch.where(velocity <= 0, -drive, -peak)
    return torch.minimum(torch.maximum(torque, minimum), maximum)


@dataclass(kw_only=True)
class RobanActuatorCfg(IdealPdActuatorCfg):
    stiffness: dict[str, float]
    damping: dict[str, float]
    effort_limit: dict[str, float]
    joint_armature: dict[str, float]
    activation_vel: float
    friction_static: float
    friction_dynamic: float

    def build(self, entity, target_ids, target_names):
        return RobanActuator(self, entity, target_ids, target_names)


class RobanActuator(IdealPdActuator[RobanActuatorCfg]):
    def edit_spec(self, spec, target_names):
        for name in target_names:
            self._mjs_actuators.append(create_motor_actuator(
                spec, name, effort_limit=self.cfg.effort_limit[name],
                armature=self.cfg.joint_armature[name], frictionloss=self.cfg.frictionloss,
                viscous_damping=self.cfg.viscous_damping, transmission_type=self.cfg.transmission_type,
            ))

    def initialize(self, mj_model, model, data, device):
        # The scalar IdealPdActuator initializer uses a single set of gains per group.
        Actuator.initialize(self, mj_model, model, data, device)
        names = self._target_names

        def per_joint(values):
            return torch.tensor([values[name] for name in names], device=device).expand(data.nworld, -1).clone()

        self.stiffness = per_joint(self.cfg.stiffness)
        self.damping = per_joint(self.cfg.damping)
        self.force_limit = per_joint(self.cfg.effort_limit)
        self.default_stiffness = self.stiffness.clone()
        self.default_damping = self.damping.clone()
        self.default_force_limit = self.force_limit.clone()
        self.ankle_ids = torch.tensor(
            [[names.index(f"leg_{side}{i}_joint") for i in (5, 6)] for side in ("l", "r")], device=device,
        )
        self.transmission = RobanAnkleTransmission(device)
        self.curves = [
            (torch.tensor([i for i, name in enumerate(names) if re.fullmatch(pattern.replace("[l,r]", "[lr]"), name)],
                          device=device), torch.tensor(points, device=device))
            for pattern, points in ROBAN_S22_TORQUE_SPEED_CURVES.items()
        ]
        self.ankle_curve = torch.tensor(ROBAN_S22_ANKLE_MOTOR_CURVE, device=device)
        # Linear torque-speed limits for joints without measured curves.
        velocity = {"waist_yaw_joint": 12.0}
        for side in ("l", "r"):
            velocity.update({f"leg_{side}{i}_joint": v for i, v in enumerate((14.6, 14.6, 12.0, 14.6, 17.0, 17.0), 1)})
            velocity.update({f"zarm_{side}{i}_joint": v for i, v in enumerate((10.5, 15.0, 15.0, 15.0), 1)})
        self.velocity_limit = per_joint(velocity)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        requested = pd_torque(self.stiffness, self.damping, cmd)
        requested -= self.cfg.friction_static * torch.tanh(cmd.vel / self.cfg.activation_vel)
        requested -= self.cfg.friction_dynamic * cmd.vel
        scale = self.force_limit / self.default_force_limit.clamp_min(1e-6)
        drive = self.force_limit * (1 - cmd.vel.abs() / self.velocity_limit).clamp(0, 1)
        for ids, points in self.curves:
            drive[:, ids] = _curve(cmd.vel[:, ids].abs(), points) * scale[:, ids]

        ids = self.ankle_ids
        drive[:, ids] = self.force_limit[:, ids]
        effort = _clip(requested, cmd.vel, self.force_limit, drive)
        pos, vel = cmd.pos[:, ids], cmd.vel[:, ids]
        jac = self.transmission.velocity_jacobian(pos[..., 0], pos[..., 1])
        motor_vel = self.transmission.joint_to_motor_velocity(jac, vel)
        motor_torque = self.transmission.joint_to_motor_torque(jac, effort[:, ids])
        motor_scale = scale[:, ids].amin(dim=-1, keepdim=True)
        peak = (self.ankle_curve[0, 1] * motor_scale).clamp(max=ROBAN_S22_ANKLE_MOTOR_TORQUE_LIMIT)
        motor_drive = _curve(motor_vel.abs(), self.ankle_curve) * motor_scale
        motor_clipped = _clip(motor_torque, motor_vel, peak, motor_drive)
        joint_torque = self.transmission.motor_to_joint_torque(jac, motor_clipped)
        # Scale both joints together to preserve the motor-space limits.
        ratio = (self.force_limit[:, ids] / joint_torque.abs().clamp_min(1e-6)).amin(dim=-1, keepdim=True)
        effort[:, ids] = joint_torque * ratio.clamp(max=1.0)
        return effort
