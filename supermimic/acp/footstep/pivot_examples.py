"""Construct zero-travel Projector supervision from annotated Frax pivot demonstrations."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .sole_clearance import PlatformSoleClearance
from .learned_motion import exit_query
from .motion_codec import pose_data
from .motion_matching import Database, heading


@torch.no_grad()
def pivot_examples(robot, db, codec, stepper, annotations, device):
    probe = PlatformSoleClearance()
    tracks, episodes = [], []
    excluded = {name.removesuffix(" mirrored") for name in db.names}
    for archive in annotations:
        manifest = json.loads(archive.read_text())
        for event in manifest["candidates"]:
            if event.get("kind", "pivot") != "pivot":
                continue
            name = Path(event["clip"]).stem.removesuffix("_motion")
            if name in excluded:
                continue
            with np.load(Path(manifest["data"])/event["clip"]) as item:
                fps = float(item["fps"])
                names = item["joint_names"].tolist()
                pose = item["joint_pos"][event["start"]:event["end"]+1]
                pose = pose[:, [*range(7), *(7+names.index(j) for j in robot.joints)]]
            # Verify swing and landing on the same sole primitives as the platform.
            clearance = probe.heights(pose)
            valid = True
            for up, down, foot in zip(event["takeoff_frames"], event["touchdown_frames"], event["feet"], strict=True):
                a, b = up-event["start"], down-event["start"]
                side = ("left", "right").index(foot)
                swing = clearance[a:b]
                if (len(swing) == 0 or swing[:, side].max() < .022 or
                        (swing[:, 1-side] <= .018).mean() < .85 or clearance[b:, side].min() > .018):
                    valid = False
                    break
            if not valid:
                continue
            times = np.arange(len(pose))/fps
            t = np.arange(int(np.floor(times[-1]*db.fps))+1)/db.fps
            sampled = np.stack([np.interp(t, times, col) for col in pose.T], axis=1)
            sampled[:, 3:7] = Slerp(times, Rotation.from_quat(pose[:, 3:7], scalar_first=True))(t).as_quat(scalar_first=True)
            # A settled endpoint supplies the one-second held-heading forecast.
            tracks.append((name, np.vstack((sampled, np.repeat(sampled[-1:], round(db.fps)+2, axis=0)))))
            episodes.append((name, len(sampled)))
    groups = sorted({name for name, _ in episodes})
    if len(groups) < 2:
        raise ValueError("Need verified pivots from multiple independent clips")
    held_groups = set(groups[::5])
    pivots = Database.__new__(Database)
    pivots._build(robot, db.fps, tracks, smooth=False, preserve_ground=True)
    pivots.scale = db.scale
    physical, features, contact, *_ = pose_data(robot, pivots, device)
    states = (torch.cat((features, codec.encode(physical, contact)), dim=1)-stepper.mean)/stepper.std
    split = [([], []), ([], [])]
    for clip, (name, length) in enumerate(episodes):
        start = np.flatnonzero(pivots.clip == clip)[0]
        ids = start + np.arange(length-1)
        yaw = np.unwrap(heading(pivots.pose[start:start+length, 3:7]))
        angle = yaw[-1]-yaw[:-1]
        zeros = np.zeros((len(ids), 2))
        delta, direction = exit_query(pivots.features[ids, 12:14], zeros, angle)
        query = pivots.features[ids].copy()
        query[:, 15:21], query[:, 21:27] = delta.reshape(-1, 6), direction.reshape(-1, 6)
        goal = np.column_stack((zeros, angle, np.ones(len(ids))))
        inputs, labels = split[int(name in held_groups)]
        inputs.append(pivots.projection_inputs(query, goal, pivots.pose_features[ids]))
        labels.append(states[ids])
    print(f"Verified platform-sole pivots: {len(episodes)} events, {len(groups)-len(held_groups)} train / {len(held_groups)} held clips")
    return [(states.new_tensor(np.concatenate(x)), torch.cat(y)) for x, y in split]
