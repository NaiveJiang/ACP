"""Compare a recorded pivot with codec reconstruction and a Stepper rollout."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from supermimic.acp.footstep.learned_motion import BoundedHeadingCommand, LearnedPlayback, checksum
from supermimic.acp.footstep.motion_codec import apply_decoded_pose
from supermimic.acp.footstep.motion_matching import Database, Robot, heading
from supermimic.acp.footstep.motion_stepper import load_latents
from supermimic.acp.footstep.play_lmm_tracker import stop_playback
from supermimic.acp.footstep.sole_clearance import SoleClearance


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(1)
    robot = Robot()
    playback = LearnedPlayback(args.lmm, robot)
    saved = torch.load(args.codec / "model.pt", map_location="cpu", weights_only=True)
    if checksum(args.codec / "model.pt") != checksum(args.lmm / "model.pt"):
        raise ValueError("Select the codec used to train this LMM")
    db = Database.from_upstream_preview(robot, args.upstream, playback.fps)
    if saved["database"] != db.projection_signature():
        raise ValueError("Select the upstream library used to train the codec")
    clip = db.names.index(args.clip)
    frames = np.flatnonzero(db.clip == clip)
    ids = frames[args.frame:args.frame + args.frames]
    if len(ids) != args.frames:
        raise ValueError("Requested range must fit inside the clip")
    raw = db.pose[ids]
    origin = raw[0].copy()
    origin[robot.root:robot.root+2] = 0.
    origin[robot.root+3:robot.root+7] = [1., 0., 0., 0.]
    yaw, shift = robot.align(raw[0], origin)
    raw = np.stack([robot.apply_alignment(pose, yaw, shift) for pose in raw])

    latent, archive_ids, *_ = load_latents(args.codec / "latent.npz", saved, playback.feature_dim, "cpu")
    indices = np.searchsorted(archive_ids, ids)
    if indices[-1] >= len(archive_ids) or not np.array_equal(archive_ids[indices], ids):
        raise ValueError("Requested window contains frames excluded before codec training")
    state = latent[indices]
    decoded, reconstructed_contact = playback.codec.decode(
        state[:, :playback.feature_dim], state[:, playback.feature_dim:]
    )
    reconstructed = apply_decoded_pose(robot, raw, decoded)
    seed = (state[0] - playback.stepper.mean) / playback.stepper.std
    playback.state = replace(playback.seed_state, motion=seed, ticks_to_project=args.frames)
    stepped = playback.forecast_reference(np.zeros(3), args.frames - 1)
    stepped_state = playback.stepper.rollout(seed[None], args.frames - 1)[0]
    stepped_state = stepped_state * playback.stepper.std + playback.stepper.mean
    _, stepped_contact = playback.codec.decode(stepped_state[:, :playback.feature_dim],
                                                stepped_state[:, playback.feature_dim:])
    contacts = {"upstream": db.stance[ids].astype(bool),
                "codec": reconstructed_contact.numpy() > 0.,
                "stepper": stepped_contact.numpy() > 0.}

    # Reproduce the normal Projector path from the standing seed at the same heading.
    playback.state = playback.seed_state
    playback.advance_reference(np.zeros(3), playback.fps // 2)
    goal = BoundedHeadingCommand((0., 0.), playback.state.yaw + np.deg2rad(args.angle), 2.8)
    probe = SoleClearance(robot)

    def committed(command, seconds):
        poses = []
        for _ in range(round(playback.fps * seconds)):
            poses.append(playback.pose_and_velocity(playback.state)[0])
            playback.advance_reference(command, 1)
        return np.stack(poses)

    tracks = {"upstream": raw, "codec": reconstructed, "stepper": stepped,
              "normal_lmm_pivot": committed(goal, 1.5)}
    for label, vx, vy in (("walk", .72, 0.), ("run", 2.2, 0.), ("side", 0., .75)):
        playback.state = playback.seed_state
        tracks[f"normal_lmm_{label}"] = committed(np.array([vx, vy, 0.]), 2.)
    for name, poses in tracks.items():
        z = np.stack([probe.heights(pose) for pose in poses])
        penetration = np.maximum(0., -z.min(axis=-1))
        yaw = np.unwrap(heading(poses[:, robot.root+3:robot.root+7]))
        stats = dict(
            track=name, frames=len(poses), yaw_deg=round(float(np.rad2deg(yaw[-1]-yaw[0])), 1),
            sole_height_range_cm=np.round(np.ptp(z, axis=0)*100, 2).tolist(),
            penetration_over_1cm_frames=int((penetration > .01).sum()),
            penetration_median_cm=round(float(np.median(penetration)*100), 2),
            penetration_worst_cm=round(float(penetration.max()*100), 2),
        )
        if name in contacts:
            contact = contacts[name]
            stats["estimated_touchdowns_left_right"] = (~contact[:-1] & contact[1:]).sum(axis=0).tolist()
        print(json.dumps(stats), flush=True)
    return playback.fps, (raw, reconstructed, stepped)


def view(fps, tracks):
    from supermimic.acp.reference_viewer import ReferenceViewer
    from supermimic.acp.render import scene_xml

    # Duplicate the complete render-only model with separate joint/body names.
    root = ET.fromstring(scene_xml(np.empty((0, 8)), show_ghost=False))
    world = root.find("worldbody")
    first = world.find("body")
    template = ET.tostring(first)
    for index in (1, 2):
        clone = ET.fromstring(template)
        for node in clone.iter():
            if name := node.get("name"):
                node.set("name", f"comparison{index}_{name}")
        world.append(clone)
    with ReferenceViewer(None, None, xml=ET.tostring(root, encoding="unicode")) as viewer:
        with viewer.viewer.lock():
            viewer.viewer.cam.distance = 4.
            viewer.viewer.cam.elevation = -16.
            viewer.viewer.cam.azimuth = 90.
            viewer.viewer.cam.lookat[:] = (0., 0., .55)
        viewer.viewer.set_texts((None, None, "Upstream | Codec | Stepper", "Looped, half speed | Space: pause"))
        while viewer.viewer.is_running():
            for frame, poses in enumerate(zip(*tracks, strict=True)):
                moved = [pose.copy() for pose in poses]
                for pose, offset in zip(moved, (-.75, 0., .75), strict=True):
                    pose[0] += offset
                if not viewer.show_pose(np.concatenate(moved), frame / fps,
                                        camera_target=np.zeros(2)):
                    return
                time.sleep(max(0., 2. / fps - .02))
            time.sleep(.35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmm", "codec", "upstream"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--clip", default="walk1_subject5")
    parser.add_argument("--frame", type=int, default=12581, help="Zero-based frame within the upstream clip")
    parser.add_argument("--frames", type=int, default=31)
    parser.add_argument("--angle", type=float, default=90.)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if args.frame < 0 or args.frames < 2:
        parser.error("Use a nonnegative start and at least two frames")
    signal.signal(signal.SIGTERM, stop_playback)
    fps, tracks = compare(args)
    if args.view:
        view(fps, tracks)


if __name__ == "__main__":
    main()
