"""Drive the S17 full-body policy with live LMM windows in MuJoCo."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, replace
import math
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from .imagined_reference import FILE as REFERENCE_FEEDBACK, ReferenceFeedback
from .gamepad import Gamepad
from .feedback_lmm import FILE as FEEDBACK_WEIGHTS, FeedbackPlayback
from .learned_motion import BoundedHeadingCommand, HeadingCommand, LearnedPlayback, checksum, load_playback
from .motion_matching import Robot, upstream_clips, upstream_clip_name
from .native_search import NativeTrackerPlayback
from .s17_alignment import spring_angle
from .reference_planner import ReferencePlanner
from .. import networks
from ..checkpoint import load_checkpoint
from ..env import TrackingSim, evaluation_surface_friction
from ..kinematics import RobotKinematics
from ..mdp import MDP, RewardCfg, unflatten_state
from ..motion import CONTROL_DT, MotionLib
from ..reference_mimic import ReferenceCfg, ReferenceTask, build_policy, check_interface
from ..robot import ROBOT_ID, default_joint_pos_list
from ..s17_actuation import DELAY_STEPS
from ...rotations import mat_to_quat, quat_to_mat, yaw_mat


class GamepadSteering:
    """Translate SDL stick input into motion commands for the LMM."""

    def __init__(self, walk_speed, run_speed, turn_speed, deadzone):
        self.walk_speed = walk_speed
        self.run_speed = run_speed
        self.turn_speed = turn_speed
        self.deadzone = deadzone
        self.reset(0.)

    def reset(self, yaw):
        self.heading = yaw
        self.aimed = False
        self.drive_at_aim = np.zeros(2)
        self.walk = self.walk_rate = 0.
        self.direction_basis = yaw
        self.turning = False

    def forward_speed(self, walk):
        self.walk, self.walk_rate = spring_angle(self.walk, self.walk_rate, float(walk),
                                                  2. * math.log(2.) / .1, CONTROL_DT)
        return self.run_speed + (self.walk_speed - self.run_speed) * self.walk

    def update(self, axes, *, walk, orbit, hold, camera_yaw):
        shaped = np.asarray(axes[:2])
        shaped = np.where(np.abs(shaped) > self.deadzone, shaped * np.abs(shaped), 0.)
        forward = self.forward_speed(walk)
        side_speed = 1.15 + (.75 - 1.15) * self.walk
        requested = shaped * [forward, side_speed] / max(1., np.abs(shaped).sum())
        speed = float(np.linalg.norm(requested))
        direction = requested / speed if speed else np.zeros(2)
        aim = np.array([axes[3], axes[2]])
        if not orbit and not hold and np.linalg.norm(aim) > self.deadzone:
            self.aimed = True
            self.drive_at_aim = direction
            self.heading = camera_yaw + math.atan2(aim[1], aim[0])
        elif not hold and speed:
            same = math.cos(math.pi / 6.)
            if self.aimed and direction[0] >= same:
                self.drive_at_aim = direction
            elif np.dot(direction, self.drive_at_aim) < same:
                self.aimed = False
            if not self.aimed:
                self.heading = math.atan2(direction[1], direction[0])
        drive = tuple(requested) if hold else (speed, 0.)
        return HeadingCommand(drive, self.heading, self.turn_speed)

    def update_direction_basis(self, axes, *, walk, robot_yaw):
        """Turn in place with the right stick and latch measured yaw on release."""
        forward = self.forward_speed(walk)
        drive, side, turn = axes[:3]
        if abs(turn) > self.deadzone:
            self.turning = True
            return np.array([0., 0., self.turn_speed * turn * abs(turn)])
        if self.turning:
            self.direction_basis = robot_yaw
            self.turning = False
        radius = math.hypot(drive, side)
        if radius <= self.deadzone:
            return np.zeros(3)
        speed = forward * min(1., radius)**2
        heading = self.direction_basis + math.atan2(side, drive)
        return HeadingCommand((speed, 0.), math.remainder(heading, math.tau), self.turn_speed)


class OmnidirectionalSteering(GamepadSteering):
    max_reverse_speed = .8  # m/s in the robot body frame
    trigger_threshold = .20
    trigger_release = .15
    turn_tolerance = math.radians(3.)

    def reset(self, yaw):
        super().reset(yaw)
        self.last_yaw = self.yaw = yaw
        self.target_yaw = None
        self.completed_yaw = None
        self.turn_origin = yaw
        self.dpad = (False, False, False)
        self.trigger_pressed = False
        self.trigger_side = None
        self.trigger_peak = 0.

    def update_omnidirectional(self, axes, *, walk, robot_yaw, dpad, triggers, preserve_drive_angle=False):
        self.yaw += math.remainder(robot_yaw - self.last_yaw, math.tau)
        self.last_yaw = robot_yaw
        forward = self.forward_speed(walk)
        stick = np.asarray(axes[:2])
        radius = np.linalg.norm(stick)
        if stick[0] < 0:
            forward = min(forward, self.max_reverse_speed)
        side_speed = 1.15 + (.75 - 1.15) * self.walk
        if preserve_drive_angle:
            throttle = float(np.clip((radius - .55) / .45, 0., 1.))
            side_speed += .60 * (1. - self.walk) * throttle**2 * (3. - 2. * throttle)
        limits = np.array([forward, side_speed])
        drive = np.zeros(2)
        if radius > self.deadzone:
            direction = stick / radius
            if preserve_drive_angle and direction[0] > 0:
                # Taper to the strafe limit beyond 45 degrees; boost only strong forward diagonals.
                angle = math.atan2(abs(direction[1]), direction[0])
                t = max(0., angle / (math.pi / 4.) - 1.)
                blend = t * t * (3. - 2. * t)
                scale = forward + blend * (limits[1] - forward)
                throttle = np.clip((radius - .75) / .25, 0., 1.)
                boost = throttle**2 * (3. - 2. * throttle) * math.sin(2. * angle)**2
                scale += .25 * (1. - self.walk) * boost
            elif preserve_drive_angle:
                scale = 1. / np.linalg.norm(direction / limits)
            else:
                scale = limits
            drive = min(1., radius)**2 * direction * scale
        manual_turn = axes[2]
        previous_dpad, self.dpad = self.dpad, dpad
        threshold = self.trigger_release if self.trigger_pressed else self.trigger_threshold
        pressed = max(triggers) > threshold
        new_trigger = pressed and not self.trigger_pressed
        self.trigger_pressed = pressed

        if abs(manual_turn) > self.deadzone:
            self.target_yaw = None
            self.completed_yaw = None
            self.trigger_side = None
            return np.r_[drive, self.turn_speed * manual_turn * abs(manual_turn)]
        if any(dpad):
            self.trigger_side = None
            self.update_dpad_turn(dpad, previous_dpad)
        else:
            self.update_trigger_turn(triggers, new_trigger)
        if self.target_yaw is None:
            return np.r_[drive, 0.]
        remaining = self.target_yaw - self.yaw
        reached = self.turn_sign * remaining <= self.turn_tolerance
        if reached or self.turn_ticks == 0:
            if reached:
                self.completed_yaw = self.target_yaw
            self.target_yaw = None
            return np.r_[drive, 0.]
        self.turn_ticks -= 1
        # Track the selected side even if a half turn starts across the yaw wrap.
        error = float(np.clip(remaining, -math.pi, math.pi))
        return HeadingCommand(tuple(drive), robot_yaw + error, self.turn_speed, error)

    def native_request(self, axes, *, walk, robot_yaw, dpad, triggers):
        """Translate one robot-gamepad tick for the S17 native matcher."""
        command = self.update_omnidirectional(axes, walk=walk, robot_yaw=robot_yaw,
                                              dpad=dpad, triggers=triggers, preserve_drive_angle=True)
        request = self.reference_command(command)
        if isinstance(request, BoundedHeadingCommand):
            return np.r_[request.drive, 0.], (robot_yaw, request.heading - self.yaw)
        return request, None

    def replay_half_turn(self, forward_speed, sign, pressed, yaw):
        """Run-stick forward, pulse D-pad down for left or full RT for right."""
        axes = (math.sqrt(forward_speed / self.run_speed), 0., 0.)
        return self.native_request(axes, walk=False, robot_yaw=yaw,
                                   dpad=(False, False, pressed and sign > 0),
                                   triggers=(0., float(pressed and sign < 0)))

    def start_turn(self, angle):
        self.target_yaw = self.turn_origin + angle
        self.completed_yaw = None
        self.turn_sign = math.copysign(1., angle)
        # Allow time to step into the turn and stop issuing it if the policy stalls.
        self.turn_ticks = math.ceil((2. + 2. * abs(angle) / self.turn_speed) / CONTROL_DT)

    def reference_command(self, command):
        # A completed turn may hold the idle pose. A new body-frame drive
        # must use the ordinary translation query, including after release.
        if self.target_yaw is None and self.completed_yaw is not None and np.any(command[:2]):
            self.completed_yaw = None
        goal = self.target_yaw if self.target_yaw is not None else self.completed_yaw
        if goal is None:
            return command
        drive = command.drive if isinstance(command, HeadingCommand) else tuple(command[:2])
        return BoundedHeadingCommand(drive, goal, self.turn_speed)

    def update_dpad_turn(self, buttons, previous):
        if not any(previous):
            self.turn_origin = self.yaw
        if not any(now and not old for now, old in zip(buttons, previous, strict=True)):
            return
        left, right, down = buttons
        side = int(left) - int(right)
        if side or down:
            self.start_turn(math.atan2(side, -int(down)))

    def update_trigger_turn(self, triggers, new_trigger):
        if new_trigger:
            self.trigger_side = int(triggers[1] > triggers[0])
            self.trigger_peak = self.trigger_threshold
            self.turn_origin = self.yaw
        if self.trigger_side is None:
            return
        amount = triggers[self.trigger_side]
        if amount <= self.trigger_release:
            self.trigger_side = None
        # A held trigger can extend the turn. Small changes in its reported value leave the target in place.
        elif amount > self.trigger_peak and (new_trigger or amount - self.trigger_peak >= .02 or amount == 1.):
            self.trigger_peak = amount
            travel = (amount - self.trigger_threshold) / (1. - self.trigger_threshold)
            signed_angle = (1 - 2 * self.trigger_side) * (1. + travel) * math.pi / 2
            self.start_turn(signed_angle)


class LiveMDP(MDP):
    """Use the trained policy's observations and fall check during open-ended playback."""

    def reward(self, state, frames, action, previous_action, *, return_self_overlap=False):
        value = action.new_zeros(len(action))
        return (value, None) if return_self_overlap else value


def initial_motion(pose, robot, kin, device):
    with TemporaryDirectory(prefix="roban-lmm-live-") as directory:
        path = Path(directory) / "standing_motion.npz"
        np.savez(path, fps=50., joint_names=robot.joints, robot_id=ROBOT_ID,
                 joint_pos=np.repeat(pose, 2, axis=0).astype(np.float32))
        np.save(Path(directory) / "standing_terrain.npy", np.empty((0, 1, 10), dtype=np.float32))
        return MotionLib([str(path)], kin, device, root=directory)


def root_body_errors(kin, actual_q, reference_q, actual_R, reference_R):
    """SO(3) root angle in degrees and per-link root-local distance in cm."""
    relative = actual_R.transpose(-1, -2) @ reference_R
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    angle = cosine.clamp(-1, 1).acos().rad2deg()
    # FK with the identity root expresses each pose in its own root frame.
    joints = torch.cat((actual_q, reference_q))
    zero = joints.new_zeros(len(joints), 3)
    identity = torch.eye(3, device=joints.device, dtype=joints.dtype).expand(len(joints), 3, 3)
    positions = kin.forward(zero, identity, zero, zero, joints, torch.zeros_like(joints))[0]
    actual, reference = positions.chunk(2)
    return angle, (actual - reference).norm(dim=-1) * 100


def body_yaw(state):
    R = state[1]
    return float(torch.atan2(R[0, 1, 0], R[0, 0, 0]))


def stop_playback(signum, frame):
    raise SystemExit(0)


@dataclass
class LiveTracker:
    playback: LearnedPlayback | FeedbackPlayback
    task: ReferenceTask
    policy: torch.nn.Module
    env: TrackingSim
    checkpoint: dict
    reference_feedback: ReferenceFeedback | None = None

    def reset(self):
        device = self.env.device
        ids = torch.zeros(1, dtype=torch.long, device=device)
        self.env.reset(ids, frames=ids)
        self.env.done_eval.zero_()
        self.env.failed_eval.zero_()
        if isinstance(self.playback, FeedbackPlayback):
            return self.playback.reset()
        if isinstance(self.playback, NativeTrackerPlayback):
            self.playback.reset()
        else:
            self.playback.state = self.playback.seed_state
        return ReferencePlanner(self.playback, offsets=self.task.cfg.offsets)

    def command(self, state, fields, history=None):
        components = fields.components()
        if self.task.cfg.body_reference:
            components = components[1:]
        window = tuple(torch.as_tensor(x, device=self.env.device, dtype=torch.float32)[None] for x in components)
        if self.task.cfg.body_reference:
            # The simulator's reference buffer still uses the common root/body tuple.
            window = (torch.zeros_like(window[1]), *window)
        if self.reference_feedback is not None:
            if history is None:
                raise ValueError("Imagined LMM playback requires controller observation history")
            window = self.reference_feedback(self.policy.obs_norm(history), window)
        anchor = None
        if self.task.cfg.root_reference == "local":
            current = window[0].new_tensor(fields.current_pose[:7])[None]
            anchor = (current[:, :3], quat_to_mat(current[:, 3:7]))
        return self.task.command_from_reference(state, window, self.env.boxes(), anchor=anchor), window

    def visible_reference(self, state, fields, fallen, window=None):
        pose = fields.future_pose[0] if fallen else fields.current_pose
        if self.reference_feedback is not None and window is not None:
            pose = pose.copy()
            # Feedback adds the same joint displacement at every reference offset.
            pose[7:] += window[4][0, 0].detach().cpu().numpy() - fields.future_pose[0, 7:]
        if self.task.cfg.root_reference == "world":
            return pose
        pose = pose.copy()
        pose[:2] = state[0][0, :2].cpu().numpy()
        if self.task.cfg.body_reference:
            return pose
        current = quat_to_mat(state[0].new_tensor(fields.current_pose[3:7]))
        rotation = quat_to_mat(state[0].new_tensor(pose[3:7]))
        adjustment = yaw_mat(state[1][0]) @ yaw_mat(current).T
        pose[3:7] = mat_to_quat(adjustment @ rotation).cpu().numpy()
        return pose

    def step(self, action, window, *, score=False):
        env, motion = self.env, self.task.motion
        ref = tuple(x[:, 0] for x in window)
        # The two-frame buffer gives the physics and fall check a fresh target each step.
        motion.root_p[1].copy_(ref[0][0])
        motion.root_R[1].copy_(ref[1][0])
        if score:
            for table, value in zip((motion.root_v, motion.root_w, motion.q, motion.qd), ref[2:], strict=True):
                table[1].copy_(value[0])
            body = self.task.mdp.kin.forward(*ref)
            for table, value in zip((motion.body_p, motion.body_R, motion.body_v, motion.body_w), body, strict=True):
                table[1].copy_(value[0])
        env.f.zero_()
        env.done_eval.zero_()
        return env.step(self.policy.project_action(action))


def load_tracker(checkpoint_path, lmm, device, ema, *, score=False, root_reference="auto", imagined_lmm=False, native_args=None):
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu", weights_only=True)
    check_interface(checkpoint)
    expected = checkpoint.get("lmm_projector_sha256")
    if expected is not None and native_args:
        raise ValueError("Select a standalone full-body controller for native MM")
    if expected is not None:
        projector = lmm / "projector.pt"
        if not projector.is_file() or checksum(projector) != expected:
            raise ValueError("Jointly trained controller and LMM Projector must use their paired weights. "
                             "For continuous LMM, use the standalone body-heading controller.")
    settings = checkpoint["args"]
    reference_data = dict(checkpoint["reference_cfg"])
    if root_reference != "auto":
        saved_mode = reference_data.get("root_reference")
        if (saved_mode == "body-heading") != (root_reference == "body-heading"):
            raise ValueError("Body-heading playback requires a checkpoint trained with the same reference interface")
        reference_data["root_reference"] = root_reference
    elif "root_reference" not in reference_data:
        # Checkpoints exported by the original joint trainer used the world path.
        reference_data["root_reference"] = "world" if checkpoint.get("training_engine") == "lmm_joint_ppo_v1" else "local"
    reference = ReferenceCfg(**reference_data)
    key = "pi_ema" if ema else "pi"
    if key not in checkpoint:
        raise ValueError(f"Checkpoint does not contain {key}")
    networks.AMP_DTYPE = torch.bfloat16 if settings.get("amp") == "bf16" else None
    robot = Robot()
    if native_args:
        library, catalogue = native_args
        clips = [(upstream_clip_name(c), c["frames"]) for c in upstream_clips(catalogue)]
        playback = NativeTrackerPlayback(*library, robot=robot, clips=clips)
        import atexit
        atexit.register(playback.close)
        planner = ReferencePlanner(playback, offsets=reference.offsets)
        seed_pose = playback.pose[None, planner.columns]
    elif (lmm / FEEDBACK_WEIGHTS).is_file():
        playback = FeedbackPlayback(lmm, device, imagined=imagined_lmm)
        if (not reference.body_reference or playback.model.offsets != tuple(reference.offsets)
                or list(robot.joints) != playback.robot_joints
                or checksum(checkpoint_path) != playback.controller_hash):
            raise ValueError("Feedback LMM expects its original S17 body-heading tracker and offsets")
        seed_pose = playback.standing_pose[None]
    else:
        if imagined_lmm:
            raise ValueError("--imagined-lmm requires a trained feedback LMM directory")
        playback = load_playback(lmm, robot)
        planner = ReferencePlanner(playback, offsets=reference.offsets)
        seed_pose = playback.forecast_reference(np.zeros(3), 0)[:, planner.columns]
    kin = RobotKinematics(device)
    motion = initial_motion(seed_pose, robot, kin, device)
    ground, box = evaluation_surface_friction(settings)
    mdp_cls = MDP if score else LiveMDP
    mdp = mdp_cls(kin, motion, torch.tensor(default_joint_pos_list(), device=device),
                  RewardCfg(w_swing_clearance=settings.get("swing_clearance_weight", 0.0),
                            w_self_collision=settings.get("self_collision_weight", 0.),
                            local_reference_root=reference.root_reference == "local",
                            body_reference=reference.body_reference),
                  independent_surface_friction=ground is not None,
                  delay_steps=DELAY_STEPS if settings.get("s17_actuators") else 0)
    task = ReferenceTask(reference, mdp)
    policy = build_policy(mdp, task, settings["hist"]).to(device)
    policy.load_state_dict(checkpoint[key])
    policy.eval()
    env = TrackingSim(1, motion, mdp, device, eval_mode=True, reference_reset_action=True,
                      ground_friction_range=None if ground is None else (ground, ground),
                      box_friction_range=None if box is None else (box, box),
                      lejulab_physics=settings.get("lejulab_physics", False),
                      primitive_soles=settings.get("primitive_soles", False))
    feedback = None
    if not native_args and (lmm / REFERENCE_FEEDBACK).is_file():
        payload = torch.load(lmm / REFERENCE_FEEDBACK, map_location=device, weights_only=True)
        if (payload["controller_sha256"] != checksum(checkpoint_path)
                or payload["projector_sha256"] != checksum(lmm / "projector.pt")):
            raise ValueError("Reference feedback needs its paired projector and controller")
        feedback = ReferenceFeedback(policy.hist).to(device).eval()
        feedback.load_state_dict(payload["model"])
    return LiveTracker(playback, task, policy, env, checkpoint, feedback)


def main():
    signal.signal(signal.SIGTERM, stop_playback)
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lmm", type=Path)
    source.add_argument("--upstream-roban", type=Path)
    parser.add_argument("--s17-search-library", nargs=3, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--phase-feedback", type=Path, help="Learned timing correction for the original three-network LMM")
    parser.add_argument("--imagined-lmm", action="store_true", help="Load world-model-refined feedback LMM weights")
    parser.add_argument("--lmm-feedback", action="store_true",
                        help="Correct continuous LMM with simulated robot state before predicting each window")
    parser.add_argument("--lmm-feedback-base", type=Path,
                        help="Original codec-compatible LMM for old continuous checkpoints without feature scale")
    parser.add_argument("--reference-only", action="store_true", help="Play the LMM pose using kinematics only")
    parser.add_argument("--ground-preview", action="store_true",
                        help="Lift the displayed reference vertically to clear the flat floor")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gamepad", action="store_true", help="Read an SDL gamepad (default)")
    mode.add_argument("--scripted", action="store_true", help="Use the given velocity/switches for a repeatable test")
    parser.add_argument("--gamepad-mode", choices=("omnidirectional", "direction-basis", "legacy"),
                        default="omnidirectional")
    parser.add_argument("--mm-stick", action="store_true",
                        help="Use the classic S17 robot gamepad translation curve for a matched-input comparison")
    parser.add_argument("--gamepad-library")
    parser.add_argument("--gamepad-wait", type=float, default=10.)
    parser.add_argument("--walk-speed", type=float, default=.72)
    parser.add_argument("--run-speed", type=float, help="Full forward stick speed (omnidirectional: 2.2 m/s, other modes: 1.55 m/s)")
    parser.add_argument("--turn-speed", type=float, default=2.8)
    parser.add_argument("--deadzone", type=float, default=.20)
    parser.add_argument("--velocity", type=float, nargs=3, default=(0., 0., 0.))
    parser.add_argument("--switch", type=float, nargs=4, action="append", default=[],
                        metavar=("TIME", "VX", "VY", "WZ"))
    parser.add_argument("--heading-switch", type=float, nargs=4, action="append", default=[],
                        metavar=("TIME", "VX", "VY", "DELTA_DEG"),
                        help="At TIME, request a signed heading change relative to the current yaw")
    parser.add_argument("--seconds", type=float, default=0., help="Use 0 for continuous interactive playback")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--tracking-report", action="store_true", help="Report 3D root rotation and root-local tracked-body position errors over each second")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--root-reference", choices=("auto", "local", "world", "body-heading"), default="auto")
    args = parser.parse_args()
    if args.upstream_roban:
        if not args.s17_search_library or args.reference_only or args.gamepad_mode != "omnidirectional" or any(
                (args.phase_feedback, args.imagined_lmm, args.lmm_feedback, args.lmm_feedback_base)):
            parser.error("Use --mm-tracker with a standalone tracker and omnidirectional controls")
        args.mm_stick = not args.scripted
    if args.tracking_report and args.reference_only:
        parser.error("--tracking-report requires simulated controller playback")
    if args.mm_stick and (args.scripted or args.gamepad_mode != "omnidirectional"):
        parser.error("--mm-stick requires omnidirectional gamepad control")
    if not args.reference_only and args.checkpoint is None:
        parser.error("--checkpoint is required for closed-loop tracking")
    if args.reference_only and ((args.lmm / FEEDBACK_WEIGHTS).is_file() or args.imagined_lmm):
        parser.error("Feedback LMM requires simulated robot observations; omit --reference-only")
    if args.lmm_feedback and args.reference_only:
        parser.error("--lmm-feedback needs simulated robot state; omit --reference-only")
    if args.lmm_feedback_base and not args.lmm_feedback:
        parser.error("--lmm-feedback-base requires --lmm-feedback")
    if args.ground_preview and (not args.reference_only or args.headless):
        parser.error("--ground-preview requires visible --reference-only playback")
    if args.run_speed is None:
        args.run_speed = 2.2 if args.gamepad_mode == "omnidirectional" else 1.55
    limits = (args.seconds, args.walk_speed, args.run_speed, args.turn_speed, args.deadzone, args.gamepad_wait)
    if (not all(math.isfinite(x) for x in (*limits, *args.velocity)) or args.seconds < 0
            or not 0 < args.walk_speed <= args.run_speed or args.turn_speed <= 0
            or not 0 <= args.deadzone < 1 or args.gamepad_wait < 0):
        parser.error("Invalid speed, dead zone, or duration")
    if (args.switch or args.heading_switch or any(args.velocity)) and not args.scripted:
        parser.error("Use --scripted with velocity or heading commands")
    if args.headless and (not args.scripted or args.seconds < CONTROL_DT):
        parser.error("--headless requires --scripted and a positive duration")
    limit = round(args.seconds / CONTROL_DT) if args.seconds else None
    schedule = {}
    for relative, switches in ((False, args.switch), (True, args.heading_switch)):
        for t, *command in switches:
            if not np.isfinite([t, *command]).all() or t <= 0:
                parser.error("Switches must contain a positive time and finite commands")
            tick = round(t / CONTROL_DT)
            if tick == 0 or tick in schedule or (limit is not None and tick >= limit):
                parser.error("Switches must be on distinct steps inside playback")
            schedule[tick] = relative, command
    try:
        play(args, schedule, limit)
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


@torch.inference_mode()
def play(args, schedule, limit):
    from .continuous_motion import ContinuousPlayback

    torch.set_num_threads(1)
    clearance = None
    if args.reference_only:
        playback = load_playback(args.lmm, Robot())
        title = "LMM reference | kinematic playback"
        if (args.lmm / REFERENCE_FEEDBACK).is_file():
            title += " | nominal (no robot feedback)"
        if args.ground_preview:
            from .sole_clearance import SoleClearance

            clearance = SoleClearance(playback.robot)
            title += " | floor clearance preview"
    else:
        tracker = load_tracker(args.checkpoint, args.lmm, args.device, args.ema,
                               root_reference=args.root_reference, imagined_lmm=args.imagined_lmm,
                               native_args=(args.s17_search_library, args.upstream_roban) if args.upstream_roban else None)
        print(f"Root reference mode: {tracker.task.cfg.root_reference}", flush=True)
        env, policy, playback = tracker.env, tracker.policy, tracker.playback
        source = "Classic MM" if args.upstream_roban else "LMM"
        title = f"{source} + S17 controller | {tracker.task.cfg.root_reference} reference"
    continuous = isinstance(playback, ContinuousPlayback)
    direct_feedback = isinstance(playback, FeedbackPlayback)
    if args.phase_feedback:
        if args.reference_only or type(playback) is not LearnedPlayback or args.lmm_feedback:
            raise ValueError("Phase feedback requires original LMM weights and a simulated controller")
        from .phase_feedback import load
        playback.phase_feedback = load(args.phase_feedback, args.lmm)
    if args.lmm_feedback:
        if not continuous:
            raise ValueError("--lmm-feedback currently supports the continuous LMM")
        playback.enable_feedback(args.lmm_feedback_base)
        title += " | robot feedback"
    elif continuous:
        playback.check_idle()
    use_direction_basis = not args.scripted and args.gamepad_mode == "direction-basis"
    use_omnidirectional = not args.scripted and args.gamepad_mode == "omnidirectional"
    steering_type = OmnidirectionalSteering if use_omnidirectional else GamepadSteering
    walk_button = "L3" if args.gamepad_mode == "omnidirectional" else "A"
    steer = steering_type(args.walk_speed, args.run_speed, args.turn_speed, args.deadzone)
    controls = {
        "omnidirectional": "Left: vx/vy  Right X: yaw rate\nD-pad / LT / RT: turn by angle",
        "direction-basis": "Left: move  Right X: turn/set forward",
        "legacy": "Left: move  Right: aim  LT: hold",
    }[args.gamepad_mode]

    def reset():
        if args.reference_only:
            playback.state = playback.seed_state
            steer.reset(playback.state.yaw)
            # Kinematic preview only displays the current pose. The next sample
            # still supplies the travel direction for stance stabilization.
            if type(playback) is LearnedPlayback:
                return ReferencePlanner(playback, offsets=(1,))
            return ReferencePlanner(playback)
        planner = tracker.reset()
        steer.reset(playback.yaw if args.upstream_roban else body_yaw(env.state()))
        return planner

    with ExitStack() as stack:
        pad = None
        if not args.scripted:
            print(f"Waiting for an SDL gamepad ({args.gamepad_wait:g} s)...", flush=True)
            pad = Gamepad(args.gamepad_library, wait=args.gamepad_wait)
            stack.callback(pad.close)
            print(f"{pad.name}: {controls}, {walk_button} walk, Start reset", flush=True)
        viewer = None
        if not args.headless:
            from ..reference_viewer import ReferenceViewer

            boxes = np.empty((0, 8)) if args.reference_only else env.boxes()[0].cpu().numpy()
            viewer = stack.enter_context(ReferenceViewer(
                None, boxes, reference_only=args.reference_only,
                primitive_soles=False if args.reference_only else env.primitive_soles,
            ))
        planner = reset()
        history, fallen = None, False
        neutral_frames = 0
        frame = episode_frame = 0
        command = np.array(args.velocity)
        fields = None
        tracking_rows = []
        start = time.monotonic()
        while (limit is None or frame < limit) and (viewer is None or viewer.viewer.is_running()):
            state = None if args.reference_only else env.state()
            if pad:
                axes, _ = pad.read(full_right=True)
                if pad.start_edge():
                    planner = reset()
                    state = None if args.reference_only else env.state()
                    history, fallen, episode_frame = None, False, 0
                    neutral_frames = 0
                    tracking_rows.clear()
                walk, orbit, zoom = pad.motion_matching_buttons()
                if use_omnidirectional:
                    walk = pad.left_stick_pressed()
                camera_yaw = 0.
                if viewer is not None:
                    with viewer.viewer.lock():
                        cam = viewer.viewer.cam
                        if orbit and args.gamepad_mode == "legacy":
                            right = np.asarray(axes[2:])
                            length = np.linalg.norm(right)
                            if length > args.deadzone:
                                left, up = right * (min(1., length)**2 / length)
                                cam.azimuth = (cam.azimuth + math.degrees(2 * CONTROL_DT) * left + 180.) % 360. - 180.
                                cam.elevation = float(np.clip(cam.elevation + math.degrees(2 * CONTROL_DT) * up, -72., 0.))
                        cam.distance = float(np.clip(cam.distance + 10 * zoom * CONTROL_DT, .1, 100.))
                        camera_yaw = math.radians(cam.azimuth)
                if use_omnidirectional:
                    robot_yaw = playback.yaw if args.upstream_roban else (playback.state.yaw if args.reference_only else body_yaw(state))
                    dpad, triggers = pad.turning_inputs()
                    command = steer.update_omnidirectional(axes, walk=walk, robot_yaw=robot_yaw,
                                                           dpad=dpad, triggers=triggers, preserve_drive_angle=args.mm_stick or getattr(playback, "mm_trajectory", False))
                elif use_direction_basis:
                    robot_yaw = playback.state.yaw if args.reference_only else body_yaw(state)
                    command = steer.update_direction_basis(axes, walk=walk, robot_yaw=robot_yaw)
                else:
                    command = steer.update(axes, walk=walk, orbit=orbit, hold=pad.hold_heading_pressed(),
                                           camera_yaw=camera_yaw)
            else:
                if frame in schedule:
                    relative, targets = schedule[frame]
                    command = np.array(targets)
                    if relative:
                        yaw = playback.yaw if args.upstream_roban else (body_yaw(state) if playback.yaw is None else playback.yaw) if direct_feedback else planner.playback.state.yaw
                        if not args.reference_only and not args.upstream_roban:
                            yaw += math.remainder(body_yaw(state) - yaw, math.tau)
                        command = BoundedHeadingCommand(tuple(targets[:2]),
                                                        yaw + math.radians(targets[2]), args.turn_speed)
            display_frame = episode_frame
            if not fallen:
                reference_command = command
                if use_omnidirectional:
                    reference_command = steer.reference_command(command)
                elif (use_direction_basis and isinstance(command, HeadingCommand)
                      and not args.reference_only and not direct_feedback):
                    _, error = command.resolve(robot_yaw)
                    reference_command = replace(command, heading=tracker.playback.state.yaw + error)
                fields = planner.plan(reference_command,
                                      measured_state=state if args.phase_feedback or args.lmm_feedback or direct_feedback else None)
                if continuous or direct_feedback:
                    ContinuousPlayback.check_window(fields)
                    neutral = (not isinstance(reference_command, HeadingCommand)
                               and np.max(np.abs(reference_command)) < .01)
                    neutral_frames = neutral_frames + 1 if neutral else 0
                    if neutral_frames >= round(1.8/CONTROL_DT):
                        ContinuousPlayback.check_neutral(fields, state)
                if not args.reference_only:
                    if args.tracking_report:
                        ref = torch.as_tensor(fields.current_pose, device=state[4].device, dtype=state[4].dtype)
                        tracking_rows.append((state[4][0].clone(), ref[7:], state[1][0].clone(), quat_to_mat(ref[3:7])))
                        if len(tracking_rows) == round(1/CONTROL_DT):
                            kin = tracker.task.mdp.kin
                            angle, body = root_body_errors(kin, *(torch.stack(x) for x in zip(*tracking_rows)))
                            by_link = body.mean(0)
                            worst = int(by_link.argmax())
                            print(f"Tracking {(episode_frame+1)*CONTROL_DT:.1f}s: root rotation {angle.mean():.1f} deg, "
                                  f"root-local bodies {by_link.mean():.1f} cm, "
                                  f"largest mean {kin.body_names[kin.tracked_idx[worst]]} {by_link[worst]:.1f} cm",
                                  flush=True)
                            tracking_rows.clear()
                    obs = env.observe()[:, None]
                    history = obs.expand(-1, policy.hist, -1) if history is None else torch.cat((history[:, 1:], obs), 1)
                    cmd, window = tracker.command(state, fields, history)
                    transition = tracker.step(policy(history, cmd), window)
                    fallen = bool(transition["term"][0])
                episode_frame += 1
            if fallen and viewer is None:
                raise RuntimeError(f"Tracking terminated at {episode_frame * CONTROL_DT:.2f} s")
            if viewer is not None:
                if fallen:
                    display_frame = episode_frame
                    state = unflatten_state(transition["s1"])
                if fallen:
                    status = "Fallen: press Start to reset"
                elif isinstance(command, HeadingCommand):
                    yaw = playback.state.yaw if args.reference_only else body_yaw(state)
                    display, error = command.resolve(yaw)
                    status = (f"vx {display[0]:+.2f}  vy {display[1]:+.2f} m/s"
                              f"   Heading error {math.degrees(error):+.0f} deg")
                else:
                    status = f"vx {command[0]:+.2f}  vy {command[1]:+.2f} m/s   wz {command[2]:+.2f} rad/s"
                if use_direction_basis:
                    status += f"   Forward basis {math.degrees(steer.direction_basis):+.0f} deg"
                time_s = display_frame * CONTROL_DT
                if args.reference_only:
                    pose = fields.current_pose
                    if clearance is not None:
                        full_pose = playback.robot.model.qpos0.copy()
                        full_pose[planner.columns] = pose
                        pose = clearance.place_above_floor(full_pose)[planner.columns]
                        status += f"  Floor lift {(pose[2] - fields.current_pose[2]) * 100:.1f} cm"
                else:
                    reference_pose = tracker.visible_reference(state, fields, fallen, window)
                viewer.viewer.set_texts((None, None,
                    f"{title}\n{controls}\n{walk_button}: walk  Start: reset  Space: pause", status))
                running = (viewer.show_pose(pose, time_s) if args.reference_only
                           else viewer.show_reference(state, reference_pose, time_s))
                if not running:
                    break
            frame += 1
        print(f"Played {frame} frames in {time.monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
