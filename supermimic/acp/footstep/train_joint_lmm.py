"""Jointly fine-tune the LMM Projector and S17 full-body tracker in MuJoCo."""

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

from .event_rollout import FootContactForces
from .finetune_lmm_contacts import atomic_checkpoint, policy_value, ppo_batch, update_controller
from .learned_motion import HeadingCommand, checksum
from .imagined_reference import FILE as FEEDBACK_FILE
from .native_search import NativeTrackerPlayback
from .reference_planner import ReferencePlanner
from .motion_matching import Robot, upstream_clip_name, upstream_clips, ROLLOUT_SOURCE, upstream_manifest
from ...rotations import mat_to_quat, quat_to_mat
from .play_lmm_tracker import root_body_errors
from .motion_matching import FOOT_OFFSET, rotate
from .play_lmm_tracker import GamepadSteering, OmnidirectionalSteering, body_yaw, load_tracker
from ..env import DECIMATION
from ..mdp import MAX_STEP_REWARD, OBS_DIM, unflatten_state
from ..robot import metadata
from ..motion import CONTROL_DT


# Times are fractions of an episode. Axes are the SDL stick convention used by play.
TRAIN = (
    ("walk_start_stop", True, [(0., (0, 0, 0, 0)), (.13, (1, 0, 0, 0)), (.70, (0, 0, 0, 0))]),
    ("run_start_stop", False, [(0., (0, 0, 0, 0)), (.13, (1, 0, 0, 0)), (.73, (0, 0, 0, 0))]),
    ("walk_turn", True, [(0., (1, 0, 0, 0)), (.34, (.6, .8, 0, 0)), (.76, (0, 0, 0, 0))]),
    ("run_reverse", False, [(0., (1, 0, 0, 0)), (.40, (-1, 0, 0, 0)), (.83, (0, 0, 0, 0))]),
    ("run_aim_right", False, [(0., (.9, 0, 0, 0)), (.33, (.9, 0, -1, 0)), (.64, (.6, 0, 0, 0))]),
    ("walk_speed_switch", True, [(0., (0, 0, 0, 0)), (.12, (.65, 0, 0, 0)), (.44, (1, 0, 0, 0)),
                                 (.71, (.55, 0, 0, 0))]),
)
VALIDATION = (
    ("walk_reverse_stop", True, [(0., (.8, 0, 0, 0)), (.36, (-1, .1, 0, 0)), (.82, (0, 0, 0, 0))]),
    ("run_left_turn_stop", False, [(0., (0, 0, 0, 0)), (.12, (1, 0, 0, 0)), (.45, (.42, .68, 0, 0)),
                                  (.82, (0, 0, 0, 0))]),
)


@dataclass(frozen=True)
class PadInput:
    axes: tuple[float, ...] = (0., 0., 0., 0.)
    dpad: tuple[bool, ...] = (False, False, False)
    triggers: tuple[float, ...] = (0., 0.)

    def mirrored(self):
        drive, side, turn, right_y = self.axes
        left, right, down = self.dpad
        return PadInput((drive, -side, -turn, right_y), (right, left, down), self.triggers[::-1])


IDLE = PadInput()
FORWARD = PadInput((1., 0., 0., 0.))
BACKWARD = PadInput((-1., 0., 0., 0.))
LEFT = PadInput((0., 1., 0., 0.))
OMNI_TRAIN = (
    ("walk_start_stop", True, [(0., IDLE), (.12, FORWARD), (.66, IDLE)]),
    ("run_start_stop", False, [(0., IDLE), (.1, FORWARD), (.67, IDLE)]),
    ("run_reverse", False, [(0., IDLE), (.12, FORWARD), (.44, BACKWARD), (.78, IDLE)]),
    ("walk_side_reverse", True, [(0., IDLE), (.12, LEFT), (.43, LEFT.mirrored()), (.78, IDLE)]),
    ("run_manual_turn", False, [(0., IDLE), (.12, FORWARD), (.38, PadInput((.8, 0., -.85, 0.))),
                                (.63, FORWARD), (.82, IDLE)]),
    ("run_into_side", False, [(0., IDLE), (.13, FORWARD), (.50, LEFT), (.79, IDLE)]),
    ("turn_90", True, [(0., IDLE), (.13, PadInput(dpad=(True, False, False))), (.22, IDLE)]),
    ("turn_180", True, [(0., IDLE), (.13, PadInput(triggers=(0., 1.))), (.22, IDLE)]),
)
OMNI_VALIDATION = (
    ("run_full_stick_stop", False, [(0., IDLE), (.08, FORWARD), (.60, IDLE)]),
    ("walk_backwards", True, [(0., IDLE), (.14, BACKWARD), (.72, IDLE)]),
    ("run_rapid_switches", False, [(0., IDLE), (.10, FORWARD), (.30, LEFT), (.46, BACKWARD),
                                  (.62, LEFT.mirrored()), (.79, IDLE)]),
    ("run_curve_stop", False, [(0., IDLE), (.09, FORWARD), (.31, PadInput((.8, .6, 1., 0.))),
                              (.54, PadInput((.8, -.6, -1., 0.))), (.75, IDLE)]),
    ("pivot_left_180", True, [(0., IDLE), (.09, PadInput(dpad=(False, False, True))), (.16, IDLE)]),
    ("pivot_right_180", True, [(0., IDLE), (.11, PadInput(triggers=(0., 1.))), (.18, IDLE)]),
    ("pivot_left_135", True, [(0., IDLE), (.16, PadInput(dpad=(True, False, True))), (.22, IDLE)]),
)


def programs_for(mode, exit_intent, validation=False, measured_teacher=False):
    if mode != "omnidirectional":
        return VALIDATION if validation else TRAIN
    base = OMNI_VALIDATION if validation else OMNI_TRAIN
    if measured_teacher:
        diagonal = PadInput((.70, -.70 if validation else .70, 0., 0.))
        base = (*base, ("fast_diagonal", False,
                        [(0., IDLE), (.12, diagonal), (.55, diagonal.mirrored()), (.87, IDLE)]))
    if not exit_intent:
        return base
    turn_at = .46 if validation else .38
    cases = []
    for walk in (True, False):
        side = (0., 1.) if validation else (1., 0.)
        turn = PadInput(FORWARD.axes, triggers=side)
        cases.append((("walk" if walk else "run") + "_turn_back", walk,
                      [(0., IDLE), (.08, FORWARD), (turn_at, turn),
                       (turn_at + .08, FORWARD), (.90, IDLE)]))
    return (*base, *cases)


def locomotion_score(state, intent):
    p, R, velocity, _, _, _ = state
    yaw = float(torch.atan2(R[0, 1, 0], R[0, 0, 0]))
    target = yaw if intent.heading is None else intent.heading
    desired = p.new_tensor(rotate(intent.drive, target))
    delta = float((velocity[0, :2] - desired).norm())
    heading_error = abs(math.remainder(target - yaw, math.tau))
    # When turning, emphasize facing the destination before matching world velocity.
    heading = .5 + .5 * math.cos(heading_error)
    tracking = math.exp(-(delta / .65)**2) * (.4 + .6 * heading)
    return tracking, heading, delta, heading_error


def omnidirectional_score(plan_intent, target_heading, state, window, steering, *, exit_intent=False):
    actual_yaw = body_yaw(state)
    _, _, velocity, omega, _, _ = state
    ref_rotation = window[1][0, 0]
    ref_yaw = float(torch.atan2(ref_rotation[1, 0], ref_rotation[0, 0]))
    if isinstance(plan_intent, HeadingCommand):
        desired_speed = np.asarray(plan_intent.drive)
        continuous_yaw = steering.yaw + math.remainder(actual_yaw - steering.last_yaw, math.tau)
        desired_yaw_rate = float(plan_intent.resolve(continuous_yaw)[0][2])
    else:
        desired_speed, desired_yaw_rate = plan_intent[:2], float(plan_intent[2])
    planar = rotate(velocity[0, :2].cpu().numpy(), -actual_yaw)
    ref_planar = rotate(window[2][0, 0, :2].cpu().numpy(), -ref_yaw)
    if exit_intent and isinstance(plan_intent, HeadingCommand) and plan_intent.heading is not None:
        # Both measured and reference velocity errors use the commanded exit heading.
        planar = rotate(velocity[0, :2].cpu().numpy(), -plan_intent.heading)
        ref_planar = rotate(window[2][0, 0, :2].cpu().numpy(), -plan_intent.heading)
    speed_error = float(np.linalg.norm(planar - desired_speed))
    ref_speed_error = float(np.linalg.norm(ref_planar - desired_speed))
    heading_error = 0. if target_heading is None else abs(math.remainder(target_heading - actual_yaw, math.tau))
    ref_heading_error = 0. if target_heading is None else abs(math.remainder(target_heading - ref_yaw, math.tau))
    yaw_rate_error = abs(float(omega[0, 2]) - desired_yaw_rate)
    ref_yaw_rate_error = abs(float(window[3][0, 0, 2]) - desired_yaw_rate)
    score = (math.exp(-(speed_error / .65)**2) + .35 * math.cos(heading_error)
             + .15 * math.exp(-yaw_rate_error**2)
             + .15 * math.exp(-(ref_speed_error / .65)**2) + .10 * math.cos(ref_heading_error)
             + .10 * math.exp(-ref_yaw_rate_error**2))
    stopped = np.linalg.norm(desired_speed) < .05 and abs(desired_yaw_rate) < .10
    return score, speed_error, heading_error, ref_heading_error, float(np.linalg.norm(planar)) if stopped else 0.


class StanceMeasurement:
    def __init__(self, env, kin):
        self.contact = FootContactForces(env)
        self.force = torch.zeros(1, 2, device=env.device)
        tracked = [kin.body_names[i] for i in kin.tracked_idx]
        self.feet = [tracked.index(name) for name in ("leg_l6_link", "leg_r6_link")]
        self.offset = torch.tensor(FOOT_OFFSET, dtype=torch.float32, device=env.device)
        self.kin = kin
        self.previous = None
        self.loaded = None

    def accumulate(self, env, substep):
        self.force.add_(self.contact.normal_force() / DECIMATION)

    def slip(self, state):
        p, R, _, _ = self.kin.forward(*state)
        centers = (p[:, self.feet] + R[:, self.feet] @ self.offset)[..., :2]
        loaded = self.force >= 20.
        if self.previous is None:
            speed = 0.
        else:
            active = loaded & self.loaded
            distance = (centers - self.previous).norm(dim=-1)
            speed = float((distance * active).sum() / active.sum().clamp_min(1)) / CONTROL_DT
        self.previous, self.loaded = centers, loaded
        return speed


class RolloutMMTeacher:
    def __init__(self, args, tracker):
        robot = Robot()
        clips = [(upstream_clip_name(c), c["frames"]) for c in upstream_clips(args.upstream_roban)]
        self.native = NativeTrackerPlayback(*args.s17_search_library, robot=robot, clips=clips)
        atexit.register(self.native.close)
        self.offsets = tracker.task.cfg.offsets
        self.kin = tracker.task.mdp.kin
        names = [self.kin.body_names[i] for i in self.kin.tracked_idx]
        self.feet = [names.index(f"leg_{s}6_link") for s in "lr"]

    def reset(self):
        self.native.reset()
        self.key = None

    def plan(self, state, intent, continuous_yaw):
        # Re-query at command transitions from the actual pose and velocity.
        # Preserve the chosen MM sequence between transitions.
        import mujoco
        key = self.native.drive(intent)
        changed = (self.key is None or key[3] != self.key[3] or
                   np.any(np.abs(np.subtract(key[:3], self.key[:3])) > [.075, .075, .12]))
        if changed:
            native = self.native
            robot = native.robot
            p, R, v, w, q, qd = state
            now = robot.model.qpos0.copy()
            now[robot.root:robot.root+7] = torch.cat((p, mat_to_quat(R)), -1)[0].cpu().numpy()
            now[robot.joint_qpos] = q[0].cpu().numpy()
            vel = np.zeros(robot.model.nv)
            adr = robot.model.jnt_dofadr[robot.free]
            vel[adr:adr+6] = torch.cat((v, (R.transpose(-1,-2) @ w[...,None]).squeeze(-1)), -1)[0].cpu().numpy()
            vel[robot.model.jnt_dofadr[[robot.model.joint(n).id for n in robot.joints]]] = qd[0].cpu().numpy()
            prev = now.copy()
            mujoco.mj_integratePos(robot.model, prev, vel, -native.dt)
            if key[3] is not None and self.key is not None and self.key[3] is None:
                # Set the native entry frame from the measured approach before committing
                # a pivot; start_turnaround scores candidates against the current clip frame.
                prior = prev.copy()
                mujoco.mj_integratePos(robot.model, prior, vel, -native.dt)
                native.anchor(prior, prev)
                native.yaw = continuous_yaw - float(state[3][0, 2]) * native.dt
                native.advance_reference(self.key[:3], 1)
            else:
                native.anchor(prev, now)
                native.yaw = continuous_yaw
            native.cached_key = None
            self.planner = ReferencePlanner(native, offsets=self.offsets)
            self.key = key
        return self.planner.plan(intent)

    def compare(self, reference, planned, outcome):
        q, R = outcome[4], outcome[1]
        teacher = q.new_tensor(reference.future_pose)
        plan = q.new_tensor(planned.future_pose)
        # All forecast offsets for the planner, first (+20ms) offset for the robot.
        targets = torch.cat((teacher, teacher[:1]))
        angles, bodies = root_body_errors(self.kin, torch.cat((plan[:,7:], q)), targets[:,7:],
            torch.cat((quat_to_mat(plan[:,3:7]), R)), quat_to_mat(targets[:,3:7]))
        feet = bodies[:, self.feet].mean(-1)
        local = bodies.mean(-1)
        quality = ((-angles / 20).exp() + (-local / 4).exp() + (-feet / 8).exp()) / 3
        values = torch.stack((angles, local, feet), dim=-1)
        return quality[:-1].mean(), quality[-1], torch.stack((values[:-1].mean(0), values[-1])).cpu().numpy()


@torch.no_grad()
def episode(tracker, ctrl_value, plan_value, program, frames, ctrl_sigma, plan_sigma, *, mirror=False,
            gamepad_mode="legacy", mm_teacher=None):
    env, policy, playback = tracker.env, tracker.policy, tracker.playback
    name, walk, controls = program
    inputs, decisions, states = [], [], []
    omni = gamepad_mode == "omnidirectional"
    steering = OmnidirectionalSteering(.72, 2.2, 2.8, .20) if omni else GamepadSteering(.72, 1.55, 2.8, .20)
    planner = tracker.reset()
    hold_heading = body_yaw(env.state())
    if omni:
        steering.reset(hold_heading)
    manual_turn = False
    stance = StanceMeasurement(env, tracker.task.mdp.kin) if omni else None
    previous_callback = env.substep_callback if omni else None
    if stance is not None:
        env.substep_callback = stance.accumulate
    history = None
    timings, axes = zip(*controls, strict=True)
    timings = np.asarray(timings)
    actual_frame = 0
    committed = 0
    diagnostics = []
    teacher_metrics = []
    if mm_teacher is not None:
        mm_teacher.reset()

    def on_commit(query, mean):
        nonlocal committed
        committed += 1
        if not plan_sigma:
            return mean
        sampled = mean + plan_sigma * torch.randn_like(mean)
        # The LMM uses inference_mode for forecasting. PPO needs ordinary input tensors.
        with torch.inference_mode(False):
            decisions.append((actual_frame, *(x.detach().clone() for x in (query, mean, sampled))))
        return sampled

    playback.on_committed_projection = on_commit
    failed = False
    try:
        for t in range(frames):
            actual_frame = t
            state = env.state()
            selected = axes[int(np.searchsorted(timings, t / frames, side="right") - 1)]
            if omni:
                pad = selected.mirrored() if mirror else selected
                command = steering.update_omnidirectional(pad.axes, walk=walk, robot_yaw=body_yaw(state),
                                                          dpad=pad.dpad, triggers=pad.triggers,
                                                          preserve_drive_angle=getattr(playback, "mm_trajectory", False))
                intent = steering.reference_command(command)
                if isinstance(intent, HeadingCommand):
                    hold_heading = intent.heading
                    manual_turn = False
                else:
                    if manual_turn:
                        hold_heading = body_yaw(state)
                    manual_turn = abs(intent[2]) > 0.
                target_heading = None if manual_turn else hold_heading
                stance.force.zero_()
            else:
                if mirror:
                    selected = (selected[0], -selected[1], -selected[2], selected[3])
                intent = steering.update(selected, walk=walk, orbit=False, hold=False, camera_yaw=0.)
            mm_window = mm_teacher.plan(state, intent, steering.yaw) if mm_teacher is not None else None
            fields = planner.plan(intent)
            o = env.observe()[:, None]
            history = o.expand(-1, policy.hist, -1) if history is None else torch.cat((history[:, 1:], o), dim=1)
            command, window = tracker.command(state, fields, history)
            mean = policy(history, command).float()
            sampled = mean + ctrl_sigma * torch.randn_like(mean) if ctrl_sigma else mean
            transition = tracker.step(sampled, window, score=True)
            outcome = unflatten_state(transition["s1"])
            failed = bool(transition["term"][0] | ~transition["valid"][0])
            style = (transition["r"] / MAX_STEP_REWARD).clamp(-2., 1.)
            if omni:
                score, speed_error, heading_error, reference_heading_error, stop_speed = omnidirectional_score(
                    intent, target_heading, outcome, window, steering, exit_intent=getattr(playback, "exit_intent", False))
                slip = stance.slip(outcome)
                reward = CONTROL_DT * (.5 * style + score - .20 * min(slip / .35, 2.))
                diagnostics.append((reference_heading_error, stop_speed, slip))
            else:
                tracking, heading, speed_error, heading_error = locomotion_score(outcome, intent)
                reward = CONTROL_DT * (.5 * style + tracking + .35 * heading)
            if mm_window is not None:
                plan_match, actual_match, errors = mm_teacher.compare(mm_window, fields, outcome)
                teacher_metrics.append(errors)
                reward = .25 * reward + CONTROL_DT * (plan_match + actual_match)
            if failed:
                reward = reward - .7
            states.append((float(style[0]), speed_error, heading_error, float(reward[0])))
            if ctrl_sigma:
                inputs.append(dict(history=history, command=command, action=sampled, mean=mean,
                                   value=policy_value(ctrl_value, policy, history, command), reward=reward))
            if failed:
                break
    finally:
        playback.on_committed_projection = None
        if stance is not None:
            env.substep_callback = previous_callback
    records = None
    if inputs:
        records = {key: torch.cat([row[key] for row in inputs]) for key in inputs[0]}
    learn_plan = None
    if records is not None and decisions:
        index, query, mean, action = zip(*decisions, strict=True)
        return_to_go = []
        running = 0.
        for row in reversed(states):
            running = row[3] + .99 * running
            return_to_go.append(running)
        target = torch.tensor(return_to_go[::-1])[list(index)]
        query, mean, action = map(torch.stack, (query, mean, action))
        estimate = plan_value(query).squeeze(-1)
        learn_plan = dict(query=query, action=action, target=target,
                          advantage=target - estimate, old_logp=normal_logp(action, mean, plan_sigma))
    metrics = np.asarray(states)
    report = dict(scenario=name, steps=len(states), failed=failed, projections=committed,
                  style=float(metrics[:, 0].mean()), velocity_mae_mps=float(metrics[:, 1].mean()),
                  heading_mae_deg=float(np.rad2deg(metrics[:, 2].mean())),
                  # Normalize by the intended duration so stopping early cannot improve selection.
                  task_return=float(metrics[:, 3].sum() / (frames * CONTROL_DT)))
    if diagnostics:
        data = np.asarray(diagnostics)
        report.update(reference_heading_mae_deg=float(np.rad2deg(data[:, 0].mean())),
                      zero_command_distance_m=float(CONTROL_DT * data[:, 1].sum()),
                      stance_speed_mean_mps=float(data[:, 2].mean()))
    if teacher_metrics:
        for prefix, values in zip(("planner", "robot"), np.mean(teacher_metrics, axis=0), strict=True):
            for metric, val in zip(("root_deg", "local_body_cm", "local_feet_cm"), values, strict=True):
                report[f"{prefix}_vs_mm_{metric}"] = float(val)
    return records, learn_plan, report


def normal_logp(action, mean, sigma):
    return -.5 * ((action - mean) / sigma).square().sum(-1)


def update_projector(projector, value, teacher, optimizer, episodes, sigma, epochs, batch_size):
    batch = {key: torch.cat([row[key] for row in episodes]) for key in episodes[0]}
    advantage = batch["advantage"]
    batch["advantage"] = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(.01)
    loss = None
    for _ in range(epochs):
        for ids in torch.randperm(len(advantage)).split(batch_size):
            sample = {key: tensor[ids] for key, tensor in batch.items()}
            query = sample["query"]
            mean = projector(query)
            ratio = (normal_logp(sample["action"], mean, sigma) - sample["old_logp"]).clamp(-10, 10).exp()
            gain = torch.minimum(ratio * sample["advantage"], ratio.clamp(.8, 1.2) * sample["advantage"])
            with torch.no_grad():
                anchor = teacher(query)
            critic = smooth_l1_loss(value(query).squeeze(-1), sample["target"])
            prior = ((mean - anchor) / sigma).square().mean()
            loss = -gain.mean() + .5 * critic + .05 * prior
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*projector.parameters(), *value.parameters()], 1., error_if_nonfinite=True)
            optimizer.step()
    return float(loss.detach())


def make_values(tracker, device):
    controller = nn.Sequential(nn.Linear(OBS_DIM + tracker.task.cmd_dim, 128), nn.SiLU(),
                               nn.Linear(128, 1)).to(device)
    planner = nn.Sequential(nn.Linear(len(tracker.playback.input_mean), 128), nn.SiLU(), nn.Linear(128, 1))
    return controller, planner


class ParallelRollout:
    """Each persistent worker owns a simulator and collects complete episodes."""

    worker = None

    def __init__(self, args):
        self.args = args
        self.tracker = load_tracker(args.checkpoint, args.lmm, args.device, True, score=True,
                                    root_reference=args.root_reference)
        self.mm_teacher = RolloutMMTeacher(args, self.tracker) if args.upstream_roban else None
        self.ctrl_value, self.plan_value = make_values(self.tracker, args.device)
        self.frames = round(args.seconds / CONTROL_DT)

    @classmethod
    def initialize(cls, args):
        # CUDA must be initialized inside the spawned process.
        torch.set_num_threads(1)
        cls.worker = cls(args)

    def run_case(self, program, mirror, seed):
        device = torch.device(self.args.device)
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices, enabled=seed is not None):
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
            return episode(
                self.tracker, self.ctrl_value, self.plan_value, program, self.frames,
                self.args.ctrl_noise if seed is not None else 0.,
                self.args.projector_noise if seed is not None else 0.,
                mirror=mirror, gamepad_mode=self.args.gamepad_mode, mm_teacher=self.mm_teacher,
            )

    def modules(self, actor):
        return actor, self.tracker.playback.projector, self.ctrl_value, self.plan_value


def collect_worker(batch):
    weights, cases = batch
    sampler = ParallelRollout.worker
    for module, state in zip(sampler.modules(sampler.tracker.policy), weights, strict=True):
        module.load_state_dict(state)
    rows = []
    for index, program, mirror, seed in cases:
        ctrl, plan, metrics = sampler.run_case(program, mirror, seed)
        if ctrl is not None:
            ctrl = {key: tensor.cpu() for key, tensor in ctrl.items()}
        rows.append((index, (ctrl, plan, metrics)))
    return rows


def collect_episodes(pool, sampler, actor, cases):
    args = sampler.args
    if pool is None:
        original = sampler.tracker.policy
        sampler.tracker.policy = actor
        try:
            return [sampler.run_case(program, mirror, seed) for _, program, mirror, seed in cases]
        finally:
            sampler.tracker.policy = original
    weights = tuple({key: value.detach().to("cpu", copy=True) for key, value in module.state_dict().items()}
                    for module in sampler.modules(actor))
    workers = min(args.rollout_workers, len(cases))
    batches = [(weights, cases[i::workers]) for i in range(workers)]
    rows = [item for result in pool.map(collect_worker, batches) for item in result]
    return [
        (None if ctrl is None else {key: tensor.to(args.device) for key, tensor in ctrl.items()}, plan, metrics)
        for _, (ctrl, plan, metrics) in sorted(rows, key=lambda row: row[0])
    ]


def validate(pool, sampler, average):
    programs = programs_for(sampler.args.gamepad_mode, getattr(sampler.tracker.playback, "exit_intent", False), validation=True,
                            measured_teacher=sampler.mm_teacher is not None)
    cases = [(index, case, False, None) for index, case in enumerate(programs)]
    return [metrics for _, _, metrics in collect_episodes(pool, sampler, average, cases)]


@torch.no_grad()
def update_average(average, actor, decay):
    for target, parameter in zip(average.parameters(), actor.parameters(), strict=True):
        target.lerp_(parameter, 1. - decay)


def quality(metrics):
    return (-sum(item["failed"] for item in metrics), float(np.mean([item["task_return"] for item in metrics])))


def no_new_falls(baseline, candidate):
    return all(old["failed"] or not new["failed"] for old, new in zip(baseline, candidate, strict=True))


def save_pair(directory, tracker, average, base_lmm, projector_payload, iteration):
    model = directory / "model"
    model.mkdir(parents=True, exist_ok=True)
    for name in ("model.pt", "stepper.pt"):
        path = model / name
        if not path.exists():
            shutil.copyfile(base_lmm / name, path)
    atomic_checkpoint(model / "projector.pt", {**projector_payload, "projector": tracker.playback.projector.state_dict()})
    checkpoint = tracker.checkpoint
    policy = {name: tensor.detach().cpu() for name, tensor in tracker.policy.state_dict().items()}
    ema = {name: tensor.detach().cpu() for name, tensor in average.state_dict().items()}
    robot = metadata(s17_actuators=checkpoint["args"].get("s17_actuators", False),
                     lejulab_physics=checkpoint["args"].get("lejulab_physics", False),
                     primitive_soles=checkpoint["args"].get("primitive_soles", False)) if iteration else checkpoint["robot"]
    payload = dict(robot=robot, args=checkpoint["args"],
                   task_interface=checkpoint["task_interface"], reference_cfg=asdict(tracker.task.cfg),
                   iteration=iteration, pi=policy, pi_ema=ema,
                   training_engine="lmm_joint_ppo_v1", lmm_projector_sha256=checksum(model / "projector.pt"))
    atomic_checkpoint(directory / "controller.pt", payload)
    if tracker.reference_feedback is not None:
        atomic_checkpoint(model / FEEDBACK_FILE, dict(model=tracker.reference_feedback.state_dict(),
                          controller_sha256=checksum(directory / "controller.pt"),
                          projector_sha256=payload["lmm_projector_sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmm", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--rollout-workers", type=int, default=1,
                        help="Persistent rollout processes sharing --device. 1 keeps in-process sampling.")
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--ctrl-noise", type=float, default=.035)
    parser.add_argument("--projector-noise", type=float, default=.025)
    parser.add_argument("--ctrl-lr", type=float, default=1e-5)
    parser.add_argument("--projector-lr", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=.95)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root-reference", choices=("local", "world", "body-heading"), default="local")
    parser.add_argument("--gamepad-mode", choices=("legacy", "omnidirectional"), default="legacy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--upstream-roban", type=Path)
    parser.add_argument("--s17-search-library", type=Path, nargs=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if bool(args.upstream_roban) != bool(args.s17_search_library):
        parser.error("Use play_motion_matching.sh --joint-rollout-mm --upstream-roban PATH")
    if args.upstream_roban and (args.gamepad_mode != "omnidirectional" or args.root_reference != "body-heading"
            or upstream_manifest(args.upstream_roban).get("trajectory_source") != ROLLOUT_SOURCE):
        parser.error("The rollout MM teacher requires a measured rollout library, omnidirectional input and body-heading")
    scalars = (args.seconds, args.ctrl_noise, args.projector_noise, args.ctrl_lr, args.projector_lr)
    if (min(args.iterations, args.episodes, args.rollout_workers, args.epochs, args.batch, args.eval_every) < 1
            or not all(math.isfinite(x) and x > 0. for x in scalars)
            or not 0. <= args.ema_decay < 1. or args.seconds < 1. or args.out.exists()):
        parser.error("Use positive settings and a new --out directory")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sampler = ParallelRollout(args)
    tracker, ctrl_value, plan_value = sampler.tracker, sampler.ctrl_value, sampler.plan_value
    actor = tracker.policy
    projector = tracker.playback.projector
    teacher = copy.deepcopy(actor).requires_grad_(False)
    average = copy.deepcopy(actor).requires_grad_(False)
    prior = copy.deepcopy(projector).requires_grad_(False)
    ctrl_opt = torch.optim.AdamW([*actor.parameters(), *ctrl_value.parameters()], lr=args.ctrl_lr)
    plan_opt = torch.optim.AdamW([*projector.parameters(), *plan_value.parameters()], lr=args.projector_lr)
    projector_payload = torch.load(args.lmm / "projector.pt", map_location="cpu", weights_only=True)
    programs = programs_for(args.gamepad_mode, getattr(tracker.playback, "exit_intent", False),
                            measured_teacher=sampler.mm_teacher is not None)
    if args.check_only:
        case = programs[-1] if args.upstream_roban else programs[1]
        ctrl, plan, metrics = sampler.run_case(case, False, args.seed)
        if not plan or not ctrl:
            raise RuntimeError("Missing planner decisions or controller actions")
        def backward_only(opt, parameters):
            def check(*args, **kwargs):
                grads = [p.grad for p in parameters if p.grad is not None]
                if not grads or not all(g.isfinite().all() for g in grads) or not any(g.abs().max() > 0 for g in grads):
                    raise RuntimeError("Missing or invalid policy gradients")
            opt.step = check
        backward_only(ctrl_opt, list(actor.parameters()))
        backward_only(plan_opt, list(projector.parameters()))
        update_controller(ppo_batch([ctrl], args.ctrl_noise), actor, ctrl_value, ctrl_opt,
                          args.ctrl_noise, 1, args.batch, teacher=teacher, anchor_weight=.025)
        update_projector(projector, plan_value, prior, plan_opt, [plan], args.projector_noise, 1, args.batch)
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            pair = Path(tmp)
            save_pair(pair, tracker, average, args.lmm, projector_payload, 0)
            reloaded = load_tracker(pair / "controller.pt", pair / "model", args.device, True)
            if (reloaded.reference_feedback is None) != (tracker.reference_feedback is None):
                raise RuntimeError("Paired playback lost its reference feedback module")
        print(json.dumps(metrics), "Both actor gradient checks and paired reload passed; no optimizer step")
        return
    args.out.mkdir(parents=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")

    pool_context = nullcontext()
    if args.rollout_workers > 1:
        pool_context = ProcessPoolExecutor(
            max_workers=args.rollout_workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=ParallelRollout.initialize, initargs=(args,),
        )
    with pool_context as pool, (args.out / "train.jsonl").open("w") as log:
        def report(row):
            record = json.dumps(row)
            print(record, flush=True)
            log.write(record + "\n")
            log.flush()

        before = validate(pool, sampler, average)
        best = quality(before)
        save_pair(args.out / "best", tracker, average, args.lmm, projector_payload, 0)
        report(dict(iteration=0, validation=before))
        for i in range(1, args.iterations + 1):
            start = time.monotonic()
            cases = []
            for j in range(args.episodes):
                case = programs[((i - 1) * args.episodes + j) % len(programs)]
                # Use a separate seed stream so serial and parallel see the same cases and mirroring.
                seed = args.seed + (i - 1) * args.episodes + j
                cases.append((j, case, bool(rng.integers(2)), seed))
            rollouts = collect_episodes(pool, sampler, actor, cases)
            controllers, plans, reports = zip(*rollouts, strict=True)
            plans = [plan for plan in plans if plan is not None]
            rollout_s = time.monotonic() - start
            if not plans:
                raise RuntimeError("No committed LMM projections observed in the joint rollout batch")
            ctrl_loss = update_controller(ppo_batch(controllers, args.ctrl_noise), actor, ctrl_value, ctrl_opt,
                                          args.ctrl_noise, args.epochs, args.batch, teacher=teacher, anchor_weight=.025)
            plan_loss = update_projector(projector, plan_value, prior, plan_opt, plans,
                                         args.projector_noise, args.epochs, args.batch)
            update_average(average, actor, args.ema_decay)
            row = dict(iteration=i, controller_loss=ctrl_loss, projector_loss=plan_loss,
                       episodes=reports, rollout_s=rollout_s, wall_s=time.monotonic() - start)
            if i % args.eval_every == 0 or i == args.iterations:
                checks = validate(pool, sampler, average)
                row["validation"] = checks
                eligible = args.gamepad_mode == "legacy" or no_new_falls(before, checks)
                row["validation_eligible"] = eligible
                row["promoted"] = False
                if eligible and quality(checks) > best:
                    best = quality(checks)
                    save_pair(args.out / "best", tracker, average, args.lmm, projector_payload, i)
                    row["promoted"] = True
            save_pair(args.out / "last", tracker, average, args.lmm, projector_payload, i)
            report(row)


if __name__ == "__main__":
    main()
