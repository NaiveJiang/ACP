"""Roban S2GEN_2 parallel ankle transmission.

Torch port of ``RobanAnkleSolver`` (lejusdk ``kuavo_solver/ankle_solver.cpp``,
``*_s2_2`` functions). Each ankle (pitch, roll) is driven by two motors through
fixed-length tendons. Tensors are laid out as ``(..., ankle, tendon)`` with
ankle order (left, right) and tendon order (left tendon, right tendon).
"""

from __future__ import annotations

import torch

Z_PITCH = -0.294
Z_ROLL = -0.018
X_PITCH = 0.03

# (x_eq, y_eq, z_eq, x_bar, z_bar, x_td, y_td, z_td, l0)
ROBAN_S2GEN2_TENDON_PARAMS = (
  (
    (
      0.02780675,
      0.0207,
      0.00367032,
      0.047123,
      -0.1595,
      0.014,
      0.023428,
      -0.0039472,
      0.12695512289393013,
    ),
    (
      0.02780675,
      -0.0186,
      0.00367032,
      0.05117,
      -0.10163,
      0.014,
      -0.023357,
      -0.0044851,
      0.18442304081686461,
    ),
  ),
  (
    (
      0.02780675,
      0.0186,
      0.00367032,
      0.05117,
      -0.10163,
      0.014,
      0.023357,
      -0.0044851,
      0.18442304081686461,
    ),
    (
      0.02780675,
      -0.0207,
      0.00367032,
      0.047123,
      -0.1595,
      0.014,
      -0.023428,
      -0.0039472,
      0.12695512289393013,
    ),
  ),
)

_EPS = 1.0e-9


def _safe_denominator(value: torch.Tensor) -> torch.Tensor:
  sign = torch.where(value >= 0.0, 1.0, -1.0).to(value.dtype)
  return torch.where(value.abs() < _EPS, sign * _EPS, value)


class RobanAnkleTransmission:
  """Joint <-> motor kinematics and statics of both Roban S2GEN_2 ankles."""

  def __init__(self, device: torch.device | str, dtype: torch.dtype = torch.float32):
    params = torch.tensor(ROBAN_S2GEN2_TENDON_PARAMS, device=device, dtype=dtype)
    (
      self.x_eq,
      self.y_eq,
      self.z_eq,
      self.x_bar,
      self.z_bar,
      self.x_td,
      self.y_td,
      self.z_td,
      self.l0,
    ) = params.unbind(-1)
    self.l_bar = torch.hypot(self.y_td, self.z_td)
    self.td_angle = torch.atan2(self.z_td, self.y_td)
    # The left tendon takes the +acos branch, the right tendon the -acos branch.
    self.branch = torch.tensor([1.0, -1.0], device=device, dtype=dtype)

  def _eq_point(self, pitch: torch.Tensor, roll: torch.Tensor):
    pitch = pitch.unsqueeze(-1)
    roll = roll.unsqueeze(-1)
    c1, s1 = torch.cos(pitch), torch.sin(pitch)
    c2, s2 = torch.cos(roll), torch.sin(roll)
    x = (
      X_PITCH + Z_ROLL * s1 + c1 * self.x_eq + s1 * s2 * self.y_eq + s1 * c2 * self.z_eq
    )
    y = c2 * self.y_eq - s2 * self.z_eq
    z = (
      (Z_PITCH - Z_ROLL)
      + Z_ROLL * c1
      - s1 * self.x_eq
      + c1 * s2 * self.y_eq
      + c1 * c2 * self.z_eq
    )
    return x, y, z, (c1, s1, c2, s2)

  def motor_position(self, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """Map ankle (pitch, roll) of shape ``(..., 2)`` to motor angles ``(..., 2, 2)``."""
    x, y, z, _ = self._eq_point(pitch, roll)
    z_rel = z - self.z_bar
    x_rel = self.x_bar + self.x_td - x
    b = torch.hypot(y, z_rel).clamp_min(_EPS)
    c_sq = (self.l0.square() - x_rel.square()).clamp_min(0.0)
    cos_arg = (self.l_bar.square() + b.square() - c_sq) / (2.0 * self.l_bar * b)
    cos_arg = cos_arg.clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7)
    return torch.atan2(z_rel, y) + self.branch * torch.acos(cos_arg) - self.td_angle

  def velocity_jacobian(self, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """Return ``A`` of shape ``(..., ankle, motor, joint)`` with ``motor_vel = A @ [pitch_vel, roll_vel]``."""
    motor = self.motor_position(pitch, roll)
    x, y, z, (c1, s1, c2, s2) = self._eq_point(pitch, roll)
    ca, sa = torch.cos(motor), torch.sin(motor)
    vx = self.x_bar + self.x_td - x
    vy = ca * self.y_td - sa * self.z_td - y
    vz = self.z_bar + sa * self.y_td + ca * self.z_td - z

    dx_dpitch = Z_ROLL * c1 - s1 * self.x_eq + c1 * s2 * self.y_eq + c1 * c2 * self.z_eq
    dz_dpitch = (
      -Z_ROLL * s1 - c1 * self.x_eq - s1 * s2 * self.y_eq - s1 * c2 * self.z_eq
    )
    dx_droll = s1 * c2 * self.y_eq - s1 * s2 * self.z_eq
    dy_droll = -s2 * self.y_eq - c2 * self.z_eq
    dz_droll = c1 * c2 * self.y_eq - c1 * s2 * self.z_eq

    # Constant tendon length: v . (d p_td / d motor) d motor = v . (d p_eq / d q) dq.
    g_motor = _safe_denominator(
      vy * (-self.y_td * sa - self.z_td * ca) + vz * (self.y_td * ca - self.z_td * sa)
    )
    g_pitch = vx * dx_dpitch + vz * dz_dpitch
    g_roll = vx * dx_droll + vy * dy_droll + vz * dz_droll
    return torch.stack((g_pitch / g_motor, g_roll / g_motor), dim=-1)

  @staticmethod
  def joint_to_motor_velocity(
    jacobian: torch.Tensor, joint_vel: torch.Tensor
  ) -> torch.Tensor:
    return torch.einsum("...mj,...j->...m", jacobian, joint_vel)

  @staticmethod
  def joint_to_motor_torque(
    jacobian: torch.Tensor, joint_torque: torch.Tensor
  ) -> torch.Tensor:
    """Solve ``A^T tau_motor = tau_joint`` for each ankle."""
    a, b = jacobian[..., 0, 0], jacobian[..., 0, 1]
    c, d = jacobian[..., 1, 0], jacobian[..., 1, 1]
    det = _safe_denominator(a * d - b * c)
    tau_pitch, tau_roll = joint_torque[..., 0], joint_torque[..., 1]
    return torch.stack(
      ((d * tau_pitch - c * tau_roll) / det, (a * tau_roll - b * tau_pitch) / det),
      dim=-1,
    )

  @staticmethod
  def motor_to_joint_torque(
    jacobian: torch.Tensor, motor_torque: torch.Tensor
  ) -> torch.Tensor:
    return torch.einsum("...mj,...m->...j", jacobian, motor_torque)
