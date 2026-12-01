"""Feedback-conditioned, zero-lookup motion windows for the body-heading tracker."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...rotations import mat_to_6d, mat_to_quat, quat_to_mat, yaw_mat
from .learned_motion import HeadingCommand
from .reference_planner import REFERENCE_OFFSETS, ReferenceWindow

FILE = "feedback_lmm.pt"
FORMAT = "roban_feedback_lmm_v1"
HISTORY = 8
OBS = 55
GOAL = 5
FRAME = 57


def unpack(pose, velocity):
    rotation = quat_to_mat(pose[..., 3:7])
    angular = (rotation @ velocity[..., 3:6, None]).squeeze(-1)
    return pose[..., :3], rotation, velocity[..., :3], angular, pose[..., 7:], velocity[..., 6:]


def features(state):
    p, rotation, velocity, angular, q, qd = state
    inverse = yaw_mat(rotation).transpose(-1, -2)
    return torch.cat((p[..., 2:3], mat_to_6d(inverse @ rotation),
                      (inverse @ velocity[..., None]).squeeze(-1),
                      (rotation.transpose(-1, -2) @ angular[..., None]).squeeze(-1), q, qd), dim=-1)


def encode_window(base, target):
    p, rotation, velocity, angular, q, qd = target
    inverse = yaw_mat(base[1]).transpose(-1, -2)[:, None]
    origin = torch.cat((base[0][:, :2], torch.zeros_like(base[0][:, 2:])), dim=-1)
    return torch.cat(((inverse @ (p-origin[:, None])[..., None]).squeeze(-1),
                      mat_to_6d(inverse @ rotation), (inverse @ velocity[..., None]).squeeze(-1),
                      (inverse @ angular[..., None]).squeeze(-1), q, qd), dim=-1)


def decode_window(base, prediction):
    p, orientation, v, w, q, qd = prediction.split((3, 6, 3, 3, 21, 21), dim=-1)
    a, b = orientation.reshape(*orientation.shape[:-1], 3, 2).unbind(-1)
    x = F.normalize(a, dim=-1)
    y = F.normalize(b-(x*b).sum(-1, keepdim=True)*x, dim=-1)
    relative = torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-1)
    current = yaw_mat(base[1])[:, None]
    origin = torch.cat((base[0][:, :2], torch.zeros_like(base[0][:, 2:])), dim=-1)
    return ((current @ p[..., None]).squeeze(-1)+origin[:, None], current @ relative,
            (current @ v[..., None]).squeeze(-1), (current @ w[..., None]).squeeze(-1), q, qd)


class FeedbackLMM(nn.Module):
    def __init__(self, offsets=REFERENCE_OFFSETS):
        super().__init__()
        self.offsets = tuple(offsets)
        self.register_buffer("input_mean", torch.zeros(OBS*HISTORY+GOAL))
        self.register_buffer("input_std", torch.ones(OBS*HISTORY+GOAL))
        self.register_buffer("output_mean", torch.zeros(len(offsets), FRAME))
        self.register_buffer("output_std", torch.ones(len(offsets), FRAME))
        self.net = nn.Sequential(nn.Linear(OBS*HISTORY+GOAL, 512), nn.LayerNorm(512), nn.SiLU(),
                                 nn.Linear(512, 512), nn.LayerNorm(512), nn.SiLU(),
                                 nn.Linear(512, len(offsets)*FRAME))

    def forward(self, history, command):
        inp = torch.cat((history.flatten(-2), command), dim=-1)
        value = self.net((inp-self.input_mean)/self.input_std)
        return value.reshape(*value.shape[:-1], len(self.offsets), FRAME)*self.output_std+self.output_mean


class FeedbackPlayback:
    def __init__(self, directory, device, *, imagined=False):
        name = f"imagined_{FILE}" if imagined else FILE
        payload = torch.load(directory/name, map_location="cpu", weights_only=True)
        if payload.get("format") != FORMAT:
            raise ValueError("Invalid feedback LMM checkpoint")
        self.model = FeedbackLMM(payload["offsets"]).to(device).eval()
        self.model.load_state_dict(payload["model"])
        self.standing_pose = payload["standing_pose"].numpy()
        self.robot_joints = payload["joints"]
        self.controller_hash = payload["controller_sha256"]
        self.reset()

    def reset(self):
        self.history = None
        self.yaw = None
        return self

    @torch.no_grad()
    def plan(self, command, *, measured_state):
        if measured_state is None:
            raise ValueError("Feedback LMM needs a current robot state")
        p, rotation, _, _, q, _ = measured_state
        yaw = float(torch.atan2(rotation[0, 1, 0], rotation[0, 0, 0]))
        self.yaw = yaw if self.yaw is None else self.yaw + math.remainder(yaw-self.yaw, math.tau)
        obs = features(measured_state)
        self.history = (obs[:, None].expand(-1, HISTORY, -1) if self.history is None
                        else torch.cat((self.history[:, 1:], obs[:, None]), dim=1))
        if isinstance(command, HeadingCommand):
            _, error = command.resolve(self.yaw)
            goal = obs.new_tensor([*command.drive, 0., error/math.pi, float(command.heading is not None)])[None]
        else:
            goal = obs.new_tensor([*command[:2], command[2], 0., 0.])[None]
        window = decode_window(measured_state, self.model(self.history, goal))
        pos, rot, v, omega, joints, qd = window
        pose = torch.cat((pos, mat_to_quat(rot), joints), dim=-1)
        current = torch.cat((p, mat_to_quat(rotation), q), dim=-1)
        return ReferenceWindow(*(x[0].cpu().numpy() for x in (current, pose, v, omega, qd)))
