"""Prepare S17 AMP clips for BlinkMimic and export simulated AMP trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.acp.kinematics import RobotKinematics
from supermimic.acp.mdp import unflatten_state
from supermimic.acp.motion import CONTROL_DT
from supermimic.acp.robot import JOINT_NAMES, MOTION_GLOB, ROBOT_ID
from supermimic.rotations import mat_to_quat, quat_to_mat, so3_log

FPS = round(1 / CONTROL_DT)
FIELDS = {
    "dof_positions": ("joint_pos", (21,)),
    "dof_velocities": ("joint_vel", (21,)),
    "body_positions": ("body_pos_w", (22, 3)),
    "body_rotations": ("body_quat_w", (22, 4)),
    "body_linear_velocities": ("body_lin_vel_w", (22, 3)),
    "body_angular_velocities": ("body_ang_vel_w", (22, 3)),
}


def read_amp(path, kin):
    with np.load(path, allow_pickle=True) as src:
        dofs, bodies = list(src["dof_names"]), list(src["body_names"])
        if set(dofs) != set(JOINT_NAMES) or len(set(bodies)) != 22 or not set(bodies) <= set(kin.body_names):
            raise ValueError(f"{path}: expected S17 joints and link names")
        if float(src["fps"].item()) != FPS:
            raise ValueError(f"{path}: expected {FPS} Hz")
        arrays = {k: np.asarray(src[k if k in src else alias], dtype=np.float32)
                  for k, (alias, _) in FIELDS.items()}
    n = len(arrays["dof_positions"])
    for key, (_, shape) in FIELDS.items():
        if n < 3 or arrays[key].shape != (n, *shape) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"{path}: invalid {key}")
    if not np.allclose(np.linalg.norm(arrays["body_rotations"], axis=-1), 1, atol=1e-3):
        raise ValueError(f"{path}: expected unit body quaternions")
    return dofs, bodies, arrays


def prepare(source, output, kin):
    paths = [source] if source.is_file() and source.suffix == ".npz" else sorted(source.rglob("*.npz"))
    if not paths:
        raise ValueError(f"No NPZ clips under {source}")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for path in paths:
        dofs, bodies, data = read_amp(path, kin)
        order, root = [dofs.index(name) for name in JOINT_NAMES], bodies.index("base_link")
        p, quat = data["body_positions"][:, root], data["body_rotations"][:, root]
        v, w = data["body_linear_velocities"][:, root], data["body_angular_velocities"][:, root]
        q, qd = data["dof_positions"][:, order], data["dof_velocities"][:, order]
        rotation = quat_to_mat(torch.from_numpy(quat))
        state = (torch.from_numpy(p), rotation, *(torch.from_numpy(x) for x in (v, w, q, qd)))
        body_order = [kin.body_names.index(name) for name in bodies]
        bp, br, _, _ = kin.forward(*state, all_bodies=True)
        if (np.max(np.linalg.norm(bp[:, body_order].numpy() - data["body_positions"], axis=-1)) > .02
                or not torch.allclose(br[:, body_order], quat_to_mat(torch.from_numpy(data["body_rotations"])), atol=.05)):
            raise ValueError(f"{path}: link poses disagree with S17 FK and wxyz quaternions")
        relative = path.relative_to(source if source.is_dir() else source.parent)
        # The standard S17 motion library searches one directory below its root.
        name = (Path("source") if relative.parent == Path(".") else relative.parent) / relative.stem
        name = name.as_posix()
        target = output / (name + "_motion.npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        local_w = (rotation.transpose(-1, -2) @ torch.from_numpy(w)[..., None]).squeeze(-1).numpy()
        np.savez_compressed(target, fps=FPS, robot_id=ROBOT_ID, joint_names=JOINT_NAMES,
                            joint_pos=np.column_stack((p, quat, q)),
                            joint_vel=np.column_stack((v, local_w, qd)), measured_velocities=True)
        np.save(output / (name + "_terrain.npy"), np.empty((0, 1, 10)))
        manifest[name] = {"source": str(path.resolve()), "frames": len(q), "body_names": bodies, "dof_names": dofs}
        print(f"{relative}: {len(q)} frames", flush=True)
    loaded = {p.relative_to(output).as_posix().removesuffix("_motion.npz")
              for p in output.glob(MOTION_GLOB)}
    if loaded != manifest.keys():
        raise ValueError(f"Motion library cannot discover clips: {sorted(manifest.keys() - loaded)}")
    (output / "amp_sources.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def export(references, capture, output, kin, clips=None):
    sources = json.loads((references / "amp_sources.json").read_text())
    report = json.loads((capture / "manifest.json").read_text())
    if not report["completed"]:
        raise ValueError("Capture is incomplete")
    expected = set(clips) if clips else set(sources)
    if unknown := expected - sources.keys():
        raise ValueError(f"Unknown reference clips: {sorted(unknown)}")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for attempt in report["attempts"]:
        name = attempt["source_clip"]
        if name not in expected:
            continue
        source = sources[name]
        with np.load(capture / attempt["raw"], allow_pickle=False) as raw:
            good = raw["transition_valid"] & ~raw["transition_terminated"]
            bad = np.flatnonzero(~good)
            n = int(bad[0]) if len(bad) else len(good)
            states = raw["state"][1:n+1]
        row = dict(attempt, source=source["source"], source_frames=source["frames"], exported_frames=n)
        if n >= 2:
            state = unflatten_state(torch.from_numpy(states))
            with np.load(references / (name + "_motion.npz"), allow_pickle=False) as ref:
                goal = torch.from_numpy(ref["joint_pos"][1:n+1])
                goal_velocity = torch.from_numpy(ref["joint_vel"][1:n+1, :3])
            root_angle = so3_log(state[1] @ quat_to_mat(goal[:, 3:7]).transpose(-1, -2))
            row.update(
                full_length=n == source["frames"] - 1,
                root_position_mae_m=float((state[0] - goal[:, :3]).norm(dim=-1).mean()),
                root_rotation_mae_deg=float(root_angle.norm(dim=-1).rad2deg().mean()),
                root_velocity_mae_m_s=float((state[2] - goal_velocity).norm(dim=-1).mean()),
                joint_mae_deg=float((state[4] - goal[:, 7:]).abs().rad2deg().mean()),
            )
            dofs, bodies = source["dof_names"], source["body_names"]
            jd = [JOINT_NAMES.index(key) for key in dofs]
            bd = [kin.body_names.index(key) for key in bodies]
            bp, br, bv, bw = kin.forward(*state, all_bodies=True)
            relative = Path(name.replace("/", "__") + "_rollout_amp.npz")
            if attempt["attempt"]:
                relative = relative.with_name(f"{relative.stem}_{attempt['attempt']:03d}.npz")
            target = output / relative
            if target.exists():
                raise ValueError(f"Duplicate AMP export path: {target}")
            np.savez_compressed(
                target, fps=FPS, dof_names=dofs, body_names=bodies,
                dof_positions=state[4][:, jd].numpy(), dof_velocities=state[5][:, jd].numpy(),
                body_positions=bp[:, bd].numpy(), body_rotations=mat_to_quat(br[:, bd]).numpy(),
                body_linear_velocities=bv[:, bd].numpy(), body_angular_velocities=bw[:, bd].numpy(),
            )
            read_amp(target, kin)
            row["amp_file"] = str(relative)
        rows.append(row)
        print(f"{name}: {n}/{source['frames'] - 1} simulated frames", flush=True)
    (output.parent / f"{output.name}_manifest.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    exported = {row["source_clip"] for row in rows if "amp_file" in row}
    if missing := expected - exported:
        raise SystemExit(f"No AMP rollout for: {sorted(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("source", type=Path, help="One AMP NPZ or a directory of AMP clips")
    prep.add_argument("output", type=Path)
    writer = modes.add_parser("export")
    writer.add_argument("references", type=Path)
    writer.add_argument("capture", type=Path)
    writer.add_argument("output", type=Path)
    writer.add_argument("--clip", action="append", help="Export only named clips; repeat to select multiple")
    args = parser.parse_args()
    if ROBOT_ID != "roban":
        parser.error("Set ACP_ROBOT=roban for S17")
    torch.set_num_threads(1)
    kin = RobotKinematics("cpu")
    if args.mode == "prepare":
        prepare(args.source, args.output, kin)
    else:
        export(args.references, args.capture, args.output, kin, args.clip)


if __name__ == "__main__":
    main()
