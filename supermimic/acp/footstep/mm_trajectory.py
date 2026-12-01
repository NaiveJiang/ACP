"""Catalogue-free planar form of the S17 controller's 60 Hz trajectory springs."""

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn


def rotate2(v: Tensor, angle: Tensor) -> Tensor:
    x, y = v.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def initial_root(
    xy: Tensor, yaw: Tensor, local_velocity: Tensor, rate: Tensor
) -> Tensor:
    return torch.cat(
        (
            xy,
            rotate2(local_velocity, yaw),
            torch.zeros_like(xy),
            yaw[:, None],
            rate[:, None],
            yaw[:, None],
        ),
        -1,
    )


class MMTrajectory(nn.Module):
    def __init__(self):
        super().__init__()
        # The spring is linear for a fixed target. Precompute its 60 successive
        # 1/60-s responses to each independent initial value, for batched/ONNX use.
        self.y = 2 * math.log(2) / (0.27 + 1e-5)
        dt = 1 / 60
        x = self.y * dt
        self.e = 1 / (1 + x + 0.48 * x * x + 0.235 * x**3)
        v, a, target = np.eye(3)
        angle, w, inc = (
            np.zeros(3),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        )
        goal = np.array([1.0, 0.0, 0.0])
        angles = []
        displacements = []
        for _ in range(60):
            goal = goal + inc * dt
            j = angle - goal
            k = w + self.y * j
            angle = self.e * (j + k * dt) + goal
            w = self.e * (w - self.y * k * dt)
            angles.append(angle)
            j = v - target
            k = a + self.y * j
            displacements.append(
                (1 - self.e) * (k / self.y**2 + j / self.y)
                - self.e * k * dt / self.y
                + target * dt
            )
            v = self.e * (j + k * dt) + target
            a = self.e * (a - k * self.y * dt)
        self.register_buffer("angle_response", torch.tensor(np.array(angles)).float())
        self.register_buffer(
            "move_response", torch.tensor(np.array(displacements)).float()
        )

    def forward(
        self,
        state: Tensor,
        xy: Tensor,
        facing: Tensor,
        drive: Tensor,
        wz: Tensor,
        finite: Tensor,
        remaining: Tensor,
        query: bool,
        body_facing: Optional[Tensor] = None,
    ):
        p, v, a = state[:, :2], state[:, 2:4], state[:, 4:6]
        yaw, w, old_goal = state[:, 6], state[:, 7], state[:, 8]
        # Clamp only out-of-distribution virtual-root offsets. Native MM already
        # bounds its character-to-simulation separation in ordinary locomotion.
        delta = p - xy
        p = xy + delta * (0.15 / delta.norm(p=2, dim=-1, keepdim=True).clamp_min(0.15))
        body = facing if body_facing is None else body_facing
        wrap = torch.atan2((body - yaw).sin(), (body - yaw).cos())
        goal = torch.where(
            finite,
            yaw + (remaining + wrap).clamp(-3.14059265, 3.14059265),
            old_goal + wz / 60.0,
        )
        err = torch.atan2((goal - yaw).sin(), (goal - yaw).cos())
        rate = torch.where(finite, 0.0, wz)
        turning = (rate != 0) & (drive.abs().sum(-1) > 0)
        desired = rotate2(drive, body)
        k = w - self.y * err
        # Keep angles continuous across the +/-pi seam.
        next_yaw = yaw + err + self.e * (-err + k / 60.0)
        next_w = self.e * (w - self.y * k / 60.0)
        da = torch.where(turning, next_yaw - yaw, 0.0)
        v0, a0 = rotate2(v, da), rotate2(a, da)
        j = v0 - desired
        slope = a0 + self.y * j
        dp = (
            (1 - self.e) * (slope / self.y**2 + j / self.y)
            - self.e * slope / (60.0 * self.y)
            + desired / 60.0
        )
        nxt = torch.cat(
            (
                p + dp,
                self.e * (j + slope / 60.0) + desired,
                self.e * (a0 - self.y * slope / 60.0),
                next_yaw[:, None],
                next_w[:, None],
                goal[:, None],
            ),
            1,
        )
        result = state.new_zeros((state.size(0), 12))
        if query:
            # Constant-heading branch uses one 1/3-s position update per point.
            pos = p
            vel = v
            acc = a
            x = self.y / 3.0
            e = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x)
            points = torch.jit.annotate(list[Tensor], [])
            directions = torch.jit.annotate(list[Tensor], [])
            for i in range(3):
                j = vel - desired
                slope = acc + self.y * j
                pos = (
                    pos
                    + (1 - e) * (slope / self.y**2 + j / self.y)
                    - e * slope / (3.0 * self.y)
                    + desired / 3.0
                )
                vel = e * (j + slope / 3.0) + desired
                acc = e * (acc - self.y * slope / 3.0)
                points.append(pos)
                t = (i + 1) / 3.0
                z = self.y * t
                decay = 1 / (1 + z + 0.48 * z * z + 0.235 * z * z * z)
                directions.append(yaw + err + decay * (-err + k * t))
            path = torch.stack(points, 1)
            angles = torch.stack(directions, 1)
            if bool((rate != 0).any()):
                future_yaw = (
                    yaw[:, None]
                    + torch.stack((err, w, rate), 1) @ self.angle_response.T
                )
                angles = torch.where(
                    (rate != 0)[:, None], future_yaw[:, 19::20], angles
                )
                # Rotation of v and a commutes with a spring step when the
                # target rotates with them. Rotate each substep displacement.
                relative = torch.stack((v, a, desired), 1)
                increments = self.move_response @ relative
                curved = p[:, None, :] + rotate2(
                    increments, future_yaw - yaw[:, None]
                ).cumsum(1)
                path = torch.where(turning[:, None, None], curved[:, 19::20], path)
            local = rotate2(path - xy[:, None, :], -facing[:, None])
            face = angles - facing[:, None]
            result = torch.cat(
                (
                    local.flatten(1),
                    torch.stack((face.cos(), face.sin()), -1).flatten(1),
                ),
                1,
            )
        return nxt, result
