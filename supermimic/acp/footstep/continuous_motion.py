"""Zero-lookup LMM that conditions every generated frame on a continuous command."""
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ...rotations import mat_to_quat, yaw_mat
from .learned_motion import HeadingCommand, LearnedPlayback, PlaybackState, checksum
from .motion_codec import load_codec
from .motion_matching import FOOT_OFFSET, rotate
from .motion_stepper import MotionStepper
from .sole_clearance import SoleClearance


FORMAT = "roban_continuous_lmm_v1"
WEIGHTS = "continuous.pt"
HISTORY = 4


def command_features(drive, rate, error, finite):
    """Use the signed remaining angle for finite turns and yaw rate for manual turns."""
    return torch.cat((drive, (rate / 3.)[..., None], (error / math.pi)[..., None], finite[..., None]), -1)


class ContinuousMotion(nn.Module):
    def __init__(self, stepper):
        super().__init__()
        self.stepper = stepper
        dim = len(stepper.mean)
        self.projector = nn.Sequential(nn.Linear(HISTORY * dim + 5, 256), nn.ELU(),
                                       nn.Linear(256, 256), nn.ELU(), nn.Linear(256, dim))
        nn.init.zeros_(self.projector[-1].weight)
        nn.init.zeros_(self.projector[-1].bias)

    def forward(self, history, command):
        current = history[..., -1, :]
        correction = self.projector(torch.cat((history.flatten(-2), command), dim=-1))
        projected = current + correction * self.stepper.delta_scale
        return self.stepper(projected)


class ContinuousPlayback(LearnedPlayback):
    """Reuse playback's pose decoder and rolling-reference API with a learned transition."""

    def __init__(self, directory: Path, robot):
        self.robot = robot
        codec_path = directory / "model.pt"
        self.codec, codec_data = load_codec(codec_path)
        saved = torch.load(directory / WEIGHTS, map_location="cpu", weights_only=True)
        if (saved.get("format") != FORMAT or saved["joints"] != list(robot.joints)
                or saved["codec_sha256"] != checksum(codec_path) or saved["fps"] != codec_data["fps"]):
            raise ValueError("The continuous LMM and codec weights are incompatible")
        self.fps = int(saved["fps"])
        self.codec_hash = saved["codec_sha256"]
        self.feature_dim = len(self.codec.feature_mean)
        self.feature_scale = saved.get("feature_scale")
        weights = saved["model"]
        stepper = MotionStepper(*(weights[f"stepper.{key}"] for key in ("mean", "std", "delta_scale")))
        self.generator = ContinuousMotion(stepper).eval()
        self.generator.load_state_dict(weights)
        self.stepper = self.generator.stepper
        seed = saved["standing_state"]
        if seed.shape != self.stepper.mean.shape or not torch.isfinite(seed).all():
            raise ValueError("Invalid continuous LMM standing seed")
        self.state = self.seed_state = PlaybackState(seed, np.zeros(2), 0., np.zeros(3))
        self.on_committed_projection = None

    def enable_feedback(self, base_lmm=None):
        from ..kinematics import RobotKinematics

        if self.feature_scale is None and base_lmm is not None:
            original = torch.load(base_lmm / "projector.pt", map_location="cpu", weights_only=True)
            if original.get("codec_sha256") != self.codec_hash:
                raise ValueError("Feedback calibration requires the original LMM with the same codec")
            self.feature_scale = original["feature_scale"]
        if (self.feature_scale is None or self.feature_scale.shape != (self.feature_dim,)
                or not torch.isfinite(self.feature_scale).all()):
            raise ValueError("Use --lmm-feedback-base with the original codec-compatible LMM")
        self.feedback_kin = RobotKinematics("cpu", tracked=["leg_l6_link", "leg_r6_link"])
        self.feedback_clearance = SoleClearance(self.robot)
        self.feedback_offset = torch.tensor(FOOT_OFFSET, dtype=torch.float32)

    @torch.inference_mode()
    def correct_from_measurement(self, measurement):
        p, rotation, velocity, angular, joints, joint_velocity = [
            x.detach().to(device="cpu", dtype=torch.float32) for x in measurement
        ]
        heading_rotation = yaw_mat(rotation)
        inverse_heading = heading_rotation.transpose(-1, -2)
        measured_yaw = math.atan2(float(rotation[0, 1, 0]), float(rotation[0, 0, 0]))
        foot, foot_rotation, foot_velocity, foot_angular = self.feedback_kin.forward(
            p, rotation, velocity, angular, joints, joint_velocity
        )
        sole_offset = foot_rotation @ self.feedback_offset
        foot = foot + sole_offset
        foot_velocity = foot_velocity + torch.cross(foot_angular, sole_offset, dim=-1)
        relative_foot = (inverse_heading[:, None] @ (foot-p[:, None])[..., None]).squeeze(-1)
        relative_foot_velocity = (inverse_heading[:, None] @ foot_velocity[..., None]).squeeze(-1)
        local_velocity = (inverse_heading @ velocity[..., None]).squeeze(-1)
        local_angular = (rotation.transpose(-1, -2) @ angular[..., None]).squeeze(-1)
        tilt = mat_to_quat(inverse_heading @ rotation)
        physical = torch.cat((p[:, 2:3], tilt, local_velocity, local_angular, joints, joint_velocity), dim=-1)

        raw_pose = self.robot.model.qpos0.copy()
        root = self.robot.root
        raw_pose[root:root+7] = torch.cat((p, mat_to_quat(rotation)), dim=-1)[0].numpy()
        raw_pose[self.robot.joint_qpos] = joints[0].numpy()
        sole = torch.as_tensor(self.feedback_clearance.heights(raw_pose), dtype=physical.dtype)
        contact = torch.sigmoid((.018-sole)/.009) * ((.8-foot_velocity[0].norm(dim=-1))/.55).clamp(0., 1.)
        latent = self.codec.encode(physical, contact[None])[0]
        measured = torch.cat((relative_foot.flatten(), relative_foot_velocity.flatten(), local_velocity[0]))
        normalized = self.state.motion
        features = normalized * self.stepper.std + self.stepper.mean
        raw = torch.cat((measured * self.feature_scale[:15], features[15:self.feature_dim], latent))
        projected = (raw-self.stepper.mean)/self.stepper.std
        if not torch.isfinite(projected).all():
            raise RuntimeError("Continuous LMM received nonfinite robot feedback")

        # Preserve the command-dependent lookahead channels and the learned history.
        motion = normalized.lerp(projected, .7)
        history = self.state.history
        if history is not None:
            history = torch.cat((history[:-1], motion[None]), dim=0)
        yaw = self.state.yaw + math.remainder(measured_yaw - self.state.yaw, math.tau)
        self.state = replace(self.state, motion=motion, history=history, xy=p[0, :2].numpy().copy(), yaw=yaw)

    @torch.inference_mode()
    def check_idle(self, seconds=30.):
        """Check free-running standing before exposing the reference to a viewer or tracker."""
        previous = self.state
        try:
            self.state = self.seed_state
            zero = np.zeros(3)
            for tick in range(round(seconds*self.fps)):
                pose, velocity, yaw_rate = self.pose_and_velocity(self.state)
                speed = float(np.linalg.norm(velocity))
                travel = float(np.linalg.norm(self.state.xy-self.seed_state.xy))
                if (not np.isfinite(pose).all() or not np.isfinite([speed, yaw_rate, travel]).all()
                        or speed > .25 or abs(yaw_rate) > .6 or travel > .65):
                    raise RuntimeError(
                        f"Continuous LMM failed idle check at {tick/self.fps:.2f} s "
                        f"(speed {speed:.2f} m/s, yaw rate {yaw_rate:.2f} rad/s, drift {travel:.2f} m)"
                    )
                self.state = self.step(self.state, zero, (velocity, yaw_rate))
        finally:
            self.state = previous

    @staticmethod
    def check_window(fields):
        poses = fields.future_pose
        linear = fields.root_linear_velocity
        angular = fields.root_angular_velocity
        if (not all(np.isfinite(x).all() for x in (poses, linear, angular, fields.joint_velocity))
                or np.linalg.norm(linear[:, :2], axis=-1).max() > 4.
                or np.linalg.norm(angular, axis=-1).max() > 9.
                or (poses[:, 2] < .45).any() or (poses[:, 2] > 1.25).any()):
            raise RuntimeError("Stopped continuous LMM playback: generated reference became unstable.")

    @staticmethod
    def check_neutral(fields, measurement=None):
        reference_speed = float(np.linalg.norm(fields.root_linear_velocity[0, :2]))
        reference_turn = abs(float(fields.root_angular_velocity[0, 2]))
        measured_speed = float(measurement[2][0, :2].norm()) if measurement is not None else 0.
        if max(reference_speed, measured_speed) > .5 or reference_turn > .8:
            raise RuntimeError(
                "Stopped continuous LMM playback: reference failed to settle at zero command "
                f"(reference {reference_speed:.2f} m/s, yaw rate {reference_turn:.2f} rad/s, "
                f"measured {measured_speed:.2f} m/s)"
            )

    def step(self, state, command, root_velocity=None, *, on_commit=None):
        if isinstance(command, HeadingCommand):
            drive = command.drive
            # Keep the signed side of unwrapped, bounded 180-degree commands.
            _, error = command.resolve(state.yaw)
            finite = command.heading is not None
            rate = 0.
        else:
            drive, rate = command[:2], float(command[2])
            error, finite = 0., False
        if root_velocity is None:
            _, velocity, yaw_rate = self.pose_and_velocity(state)
        else:
            velocity, yaw_rate = root_velocity
        angle = yaw_rate / self.fps
        xy = state.xy + rotate(velocity, state.yaw + .5 * angle) / self.fps
        history = state.history
        if history is None:
            history = state.motion.expand(HISTORY, -1)
        goal = state.motion.new_tensor([*drive, rate / 3., error / math.pi, float(finite)])
        motion = self.generator(history, goal)
        return replace(state, motion=motion, xy=xy, yaw=state.yaw + angle,
                       history=torch.cat((history[1:], motion[None]), dim=0))
