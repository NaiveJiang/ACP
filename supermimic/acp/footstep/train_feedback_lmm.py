"""Fit a measured-state LMM, then optionally refine it through a frozen dynamics model."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from ...rotations import yaw_mat
from ..blink_contact import BlinkContactWorldModel
from ..checkpoint import load_checkpoint
from ..kinematics import RobotKinematics
from ..mdp import INV_DIM, XI_DIM, MDP, RewardCfg, normalize_xi
from ..motion import CONTROL_DT
from ..networks import WorldModel
from ..reference_mimic import ReferenceCfg, ReferenceTask, build_policy, check_interface
from ..robot import JOINT_NAMES, NUM_J, default_joint_pos_list
from .feedback_lmm import (FILE, FORMAT, FRAME, GOAL, HISTORY, FeedbackLMM,
                           decode_window, encode_window, features, unpack)
from .learned_motion import checksum


class Capture:
    def __init__(self, directory, offsets, policy_history, device, command_captures=()):
        manifest = json.loads((directory/"manifest.json").read_text())
        if not manifest.get("completed"):
            raise ValueError("Select a completed Frax rollout")
        parts = []
        tick = np.arange(-max(policy_history, HISTORY)+1, 1)
        limit = offsets[-1]
        self.standing = None
        index = 0
        rows = []
        idle_rows = []
        beginnings = []
        for entry in manifest["attempts"]:
            if not entry.get("successful") or "samples" not in entry:
                continue
            with np.load(directory/entry["samples"], allow_pickle=False) as sample:
                if (tuple(sample["joint_names"]) != tuple(JOINT_NAMES)
                        or not math.isclose(float(sample["fps"])*CONTROL_DT, 1.)):
                    raise ValueError("Rollout joints or sample rate do not match the S17 tracker")
                values = tuple(sample[key] for key in (
                    "qpos", "qvel", "reference_qpos", "reference_qvel", "observation", "previous_action"
                ))
            n = len(values[0])
            if not all(len(a) == n and np.isfinite(a).all() for a in values):
                raise ValueError("Invalid rollout alignment")
            start = np.arange(-tick[0], n-limit)
            if len(start) == 0:
                continue
            upstream = entry["upstream"]
            held = (upstream["reference_start_frame_50hz"] // 300) % 7 == 2
            rows.append((start+index, np.full(len(start), held, dtype=bool)))
            if self.standing is None and upstream["category"] == "idle":
                self.standing = values[2][0]
            if upstream["category"] == "idle" and not held:
                speed = np.linalg.norm(values[3][:, :2], axis=-1)
                turn = np.abs(values[3][:, 5])
                valid = np.r_[0, np.cumsum((speed > .10) | (turn > .30))]
                quiet = start[(valid[start+limit+1]-valid[start]) == 0]
                idle_rows.extend(quiet+index)
            parts.append(values)
            beginnings.append(np.full(n, index, dtype=np.int64))
            index += n
        if self.standing is None or not rows:
            raise ValueError("Capture needs standing and moving samples")
        self.controller_hash = manifest.get("checkpoint_sha256")
        self.command_begin = index
        command_values, target_values, recorded, curated = [], [], [], []
        for bundle in command_captures:
            production = json.loads((bundle/"manifest.json").read_text())
            if (production["controller_sha256"] != self.controller_hash
                    or tuple(production["offsets"]) != tuple(offsets)):
                raise ValueError("Command captures must use the same controller and reference horizon")
            for episode in production["episodes"]:
                with np.load(bundle/episode["file"], allow_pickle=False) as sample:
                    values = tuple(sample[key] for key in (
                        "qpos", "qvel", "reference_qpos", "reference_qvel", "observation", "previous_action"
                    ))
                    labeled, target = sample["command"], sample["target"]
                n = len(values[0])
                if (labeled.shape != (n, GOAL) or target.shape != (n, len(offsets), FRAME)
                        or not all(len(a) == n and np.isfinite(a).all() for a in (*values, labeled, target))):
                    raise ValueError("Invalid recorded-command rollout alignment")
                # Keep enough subsequent measured poses for all supported imagination horizons.
                usable = np.arange(max(0, n-limit))+index
                held = bool(episode["held"])
                rows.append((usable, np.full(len(usable), held, dtype=bool)))
                if not held:
                    recorded.extend(usable)
                    if episode.get("single_step") or episode["file"].startswith("lafan_single_step_"):
                        curated.extend(usable[labeled[:len(usable), 4] == 1.])
                parts.append(values)
                beginnings.append(np.full(n, index, dtype=np.int64))
                command_values.append(labeled)
                target_values.append(target)
                index += n
        self.standing = torch.as_tensor(self.standing)
        self.position, self.velocity, self.reference, self.reference_velocity, self.observation, self.action = [
            torch.as_tensor(np.concatenate(col), dtype=torch.float32, device=device) for col in zip(*parts, strict=True)
        ]
        self.obs = features(unpack(self.position, self.velocity))
        self.tick = torch.arange(1-HISTORY, 1, device=device)
        self.policy_tick = torch.arange(1-policy_history, 1, device=device)
        self.beginnings = torch.as_tensor(np.concatenate(beginnings), device=device)
        self.offsets = torch.as_tensor(offsets, device=device)
        self.tail = torch.arange(limit-5, limit+1, device=device)
        idx, held = map(np.concatenate, zip(*rows, strict=True))
        self.train = torch.as_tensor(idx[~held], device=device)
        self.held = torch.as_tensor(idx[held], device=device)
        self.idle = torch.as_tensor(idle_rows, dtype=torch.long, device=device)
        self.recorded = torch.as_tensor(recorded, dtype=torch.long, device=device)
        self.curated = torch.as_tensor(curated, dtype=torch.long, device=device)
        self.commands = (torch.as_tensor(np.concatenate(command_values), device=device)
                         if command_values else None)
        self.targets = (torch.as_tensor(np.concatenate(target_values), device=device)
                        if target_values else None)
        self.surface = manifest.get("surface_friction", {})
        if not len(self.train) or not len(self.held):
            raise ValueError("Need separate training and validation episodes")

    def batch(self, ids, mode):
        state = unpack(self.position[ids], self.velocity[ids])
        future = ids[:, None] + self.offsets
        raw = unpack(self.reference[future], self.reference_velocity[future])
        target = encode_window(state, raw)
        tail = ids[:, None]+self.tail
        tail_ref = unpack(self.reference[tail], self.reference_velocity[tail])
        velocity = (yaw_mat(tail_ref[1]).transpose(-1, -2) @ tail_ref[2][..., None]).squeeze(-1)
        drive = velocity[..., :2].mean(dim=1)
        steady = velocity[..., :2].norm(dim=-1).amax(dim=1) < .07
        drive = torch.where(steady[:, None], 0., drive)
        local_yaw = torch.atan2(target[:, -1, 5], target[:, -1, 3])
        omega = (raw[3][..., 2]).mean(dim=1)
        omega = torch.where((omega.abs() < .1) & (local_yaw.abs() < .1), 0., omega)
        # The rollout tracks offline references, so these are hindsight motion goals.
        command = torch.cat((drive, (omega*(1-mode))[:, None], (local_yaw*mode/math.pi)[:, None], mode[:, None]), -1)
        if self.commands is not None:
            taped = ids >= self.command_begin
            row = (ids-self.command_begin).clamp_min(0)
            command = torch.where(taped[:, None], self.commands[row], command)
            target = torch.where(taped[:, None, None], self.targets[row], target)
        return state, self.obs[self.history_ids(ids, self.tick)], command, target

    def history_ids(self, ids, offsets):
        return torch.maximum(ids[:, None]+offsets, self.beginnings[ids, None])

    def held_command_window(self, ids, steps):
        if self.commands is None:
            return torch.ones_like(ids, dtype=torch.bool)
        # Angle error changes while holding a heading; velocity and finite-mode
        # switches are external and must never leak into imagination labels.
        taped = ids >= self.command_begin
        rows = (ids-self.command_begin).clamp_min(0)
        seq = self.commands[rows[:, None]+torch.arange(steps+1, device=ids.device)]
        change = seq- seq[:, :1]
        return ~taped | ((change[..., (0,1,2,4)].abs() < .001).all(dim=(1,2)))


def yaw_error(a, b):
    local = yaw_mat(a).transpose(-1,-2) @ yaw_mat(b)
    return torch.atan2(local[..., 1, 0], local[..., 0, 0])


class Imagination:
    def __init__(self, checkpoint, cfg, device):
        settings = checkpoint["args"]
        if settings.get("s17_actuators"):
            raise ValueError("This imagination runner expects the no-delay RoBan controller")
        kin = RobotKinematics(device)
        dim = 465  # MDP's fixed 31 × 15 privileged height scan
        context = checkpoint["wm"]["net.0.weight"].shape[-1] - (INV_DIM+NUM_J+dim)
        if context not in (XI_DIM, XI_DIM+1):
            raise ValueError("Unsupported world-model context dimension")
        self.mdp = MDP(kin, None, torch.tensor(default_joint_pos_list(), device=device), RewardCfg(body_reference=True),
                       independent_surface_friction=context == XI_DIM+1)
        self.task = ReferenceTask(cfg, self.mdp)
        self.actor = build_policy(self.mdp, self.task, settings["hist"]).to(device).eval()
        self.actor.load_state_dict(checkpoint["pi_ema"])
        kind = BlinkContactWorldModel if "inc_norm.count" in checkpoint["wm"] else WorldModel
        self.world = kind(self.mdp.scan_dim, settings["wm_hidden"], context_dim=context).to(device).eval()
        self.world.load_state_dict(checkpoint["wm"])
        self.world.requires_grad_(False)
        self.actor.requires_grad_(False)

    def loss(self, model, capture, ids, state, history, command, steps):
        controller_history = capture.observation[capture.history_ids(ids, capture.policy_tick)]
        xi = history.new_zeros(len(ids), self.mdp.context_dim)
        xi[:, 0] = capture.surface.get("ground", 1.)
        if xi.shape[1] > XI_DIM:
            xi[:, XI_DIM] = capture.surface.get("box", 1.)
        context = normalize_xi(xi)
        boxes = xi.new_zeros(len(ids), 0, 8)
        loss = history.new_zeros(())
        for t in range(steps):
            before = state[1]
            window = decode_window(state, model(history, command))
            act = self.actor(controller_history, self.task.command_from_reference(state, window, boxes))
            state = self.world.step(state, act, context, self.mdp.scan(state, boxes))
            history = torch.cat((history[:, 1:], features(state)[:, None]), dim=1)
            obs = self.mdp.obs(state, act, xi)
            controller_history = torch.cat((controller_history[:, 1:], obs[:, None]), dim=1)
            residual = (command[:, 3]-yaw_error(before, state[1])/math.pi)*command[:, 4]
            command = torch.cat((command[:, :3], residual[:, None], command[:, 4:]), dim=-1)
            heading = yaw_mat(state[1]).transpose(-1,-2)
            speed = (heading @ state[2][..., None]).squeeze(-1)[..., :2]
            teacher = unpack(capture.reference[ids+t+1], capture.reference_velocity[ids+t+1])
            loss = loss + F.smooth_l1_loss(state[4], teacher[4]) + .2*F.smooth_l1_loss(state[2], teacher[2])
            loss = loss + .1*F.smooth_l1_loss(speed, command[:, :2])
            loss = loss + .2*F.smooth_l1_loss(state[1][..., 2, :], teacher[1][..., 2, :])
            angle = yaw_error(state[1], teacher[1])
            loss = loss + .25*F.smooth_l1_loss(angle/.30, torch.zeros_like(angle))
        return loss/steps


def supervised(model, capture, ids, mode, idle_count=0):
    state, history, command, target = capture.batch(ids, mode)
    if idle_count:
        command = command.clone()
        command[-idle_count:] = 0.
    output = model(history, command)
    loss = F.smooth_l1_loss((output-target)/model.output_std, torch.zeros_like(target))
    if idle_count:
        standing = output[-idle_count:]
        # The source window is quiet throughout, so zero commanded motion is
        # paired with stationary posture, not a mislabeled walking prefix.
        loss = loss + .35*standing[..., 9:12].square().mean() + .15*standing[..., 14].square().mean()
    return loss, output, target, state, history, command


@torch.no_grad()
def validate(model, capture, held):
    rows = []
    for ids in held.split(256):
        for mode in (0., 1.):
            flag = torch.full_like(ids, mode, dtype=torch.float32)
            loss, prediction, target, *_ = supervised(model, capture, ids, flag)
            a = torch.atan2(prediction[..., 5], prediction[..., 3])
            b = torch.atan2(target[..., 5], target[..., 3])
            error = torch.atan2((a-b).sin(), (a-b).cos()).abs()
            rows.append(len(ids)*torch.stack((loss, error[:, -1].mean()*180./math.pi,
                                              (prediction[..., 15:36]-target[..., 15:36]).abs().mean()*180./math.pi)))
    scores = torch.stack(rows).sum(0).div(2*len(held)).tolist()
    return dict(zip(("loss", "terminal_heading_mae_deg", "joint_mae_deg"), scores, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "controller", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--init-supervised", type=Path, help="Use an existing supervised checkpoint for imagination only")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--world-model-steps", type=int, default=0)
    parser.add_argument("--command-capture", type=Path, nargs="+", default=())
    parser.add_argument("--imagine-horizon", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (min(args.batch, args.eval_every, args.imagine_horizon) < 1
            or min(args.steps, args.world_model_steps) < 0
            or (args.steps == 0 and (not args.init_supervised or not args.world_model_steps))
            or (args.init_supervised and args.steps)):
        parser.error("Use positive training settings")
    if not 1 <= args.imagine_horizon <= 32:
        parser.error("Use an imagination horizon of at most 32 control steps")
    if args.out.exists():
        parser.error("Use a new output directory")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    checkpoint = load_checkpoint(args.controller, map_location="cpu", weights_only=True)
    check_interface(checkpoint)
    cfg = ReferenceCfg(**checkpoint["reference_cfg"])
    if not cfg.body_reference:
        parser.error("Feedback LMM requires the body-heading tracker")
    capture = Capture(args.capture, cfg.offsets, checkpoint["args"]["hist"], args.device, args.command_capture)
    identity = checksum(args.controller)
    if capture.controller_hash != identity:
        parser.error("The capture must use the same controller checkpoint")
    model = FeedbackLMM(cfg.offsets).to(args.device)
    if args.init_supervised:
        prior = torch.load(args.init_supervised, map_location="cpu", weights_only=True)
        if (prior.get("format") != FORMAT or prior.get("controller_sha256") != identity
                or tuple(prior.get("offsets", ())) != tuple(cfg.offsets)
                or tuple(prior.get("joints", ())) != tuple(JOINT_NAMES)):
            parser.error("The supervised checkpoint must match the tracker and reference offsets")
    with torch.no_grad():
        fit = capture.train[torch.randperm(len(capture.train), device=args.device)[:4096]]
        _, history, command, values = capture.batch(fit, (torch.rand(len(fit), device=args.device) < .5).float())
        features_in = torch.cat((history.flatten(1), command), dim=-1)
        model.input_mean.copy_(features_in.mean(0))
        model.input_std.copy_(features_in.std(0).clamp_min(.035))
        model.output_mean.copy_(values.mean(0))
        model.output_std.copy_(values.std(0).clamp_min(.035))
    held = capture.held[torch.randperm(len(capture.held), device=args.device)[:768]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
    args.out.mkdir(parents=True)
    if args.init_supervised:
        shutil.copyfile(args.init_supervised, args.out/FILE)
    (args.out/"args.json").write_text(json.dumps(vars(args), default=str, indent=2)+"\n")
    print(f"{len(capture.train)} training, {len(capture.held)} held-out, {len(capture.idle)} quiet "
          f"and {len(capture.recorded)} recorded-command training windows "
          f"({len(capture.curated)} curated single-step starts)",
          flush=True)

    def save(path, step, metrics):
        torch.save(dict(format=FORMAT, offsets=model.offsets, model=model.state_dict(), step=step,
                        joints=list(JOINT_NAMES), controller_sha256=identity, standing_pose=capture.standing,
                        metrics=metrics), path)

    with (args.out/"train.jsonl").open("w") as log:
        for phase, steps in (("supervised", args.steps), ("imagination", args.world_model_steps)):
            if not steps:
                continue
            world = None if phase == "supervised" else Imagination(checkpoint, cfg, args.device)
            if world:
                model.load_state_dict(torch.load(args.out/FILE, map_location=args.device, weights_only=True)["model"])
                optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5)
            best = math.inf
            for i in range(steps+1):
                imaginary = None
                if i:
                    idle_count = args.batch//5 if len(capture.idle) else 0
                    recorded_count = args.batch//2 if len(capture.recorded) else 0
                    curated_count = recorded_count//3 if len(capture.curated) else 0
                    ids = capture.train[torch.randint(len(capture.train),
                        (args.batch-idle_count-recorded_count,), device=args.device)]
                    if recorded_count:
                        picks = torch.randint(len(capture.recorded), (recorded_count-curated_count,), device=args.device)
                        ids = torch.cat((ids, capture.recorded[picks]))
                    if curated_count:
                        picks = torch.randint(len(capture.curated), (curated_count,), device=args.device)
                        ids = torch.cat((ids, capture.curated[picks]))
                    if idle_count:
                        picks = torch.randint(len(capture.idle), (idle_count,), device=args.device)
                        ids = torch.cat((ids, capture.idle[picks]))
                    mode = (torch.rand(len(ids), device=args.device) < .5).float()
                    loss, _, _, state, history, command = supervised(model, capture, ids, mode, idle_count)
                    if world:
                        eligible = torch.nonzero(capture.held_command_window(ids, args.imagine_horizon)).flatten()
                        if len(eligible):
                            take = eligible[torch.randperm(len(eligible), device=ids.device)[:24]]
                            imaginary = world.loss(model, capture, ids[take], tuple(x[take] for x in state),
                                                   history[take], command[take], args.imagine_horizon)
                            loss = loss + .3*imaginary
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                    optimizer.step()
                if i % args.eval_every == 0 or i == steps:
                    scores = validate(model, capture, held)
                    row = dict(phase=phase, step=i, **scores)
                    if imaginary is not None:
                        row["imagination_loss"] = float(imaginary.detach())
                    record = json.dumps(row)
                    print(record, flush=True)
                    log.write(record+"\n")
                    log.flush()
                    if i and scores["loss"] < best:
                        best = scores["loss"]
                        save(args.out/(FILE if world is None else "imagined_"+FILE), i, scores)


if __name__ == "__main__":
    main()
