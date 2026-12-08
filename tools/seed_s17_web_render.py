"""Kinematic S17 playback of the robot NPZ windows selected by the SEED matcher."""
import io
import json
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from supermimic.acp.footstep.motion_matching import add_motion_floor


class RobotLibrary:
    def __init__(self, directory, robot):
        with (directory / "index.jsonl").open() as stream:
            self.paths = {r["filename"]: directory / r["motion"] for r in map(json.loads, stream)}
        spec = mujoco.MjSpec.from_file(str(robot / "xml/biped_s17_verified_handball_fixedhead.xml"))
        add_motion_floor(spec, "ground")
        spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
        self.model = spec.compile()
        with np.load(next(iter(self.paths.values()))) as f:
            self.names = f["joint_names"].tolist()
        self.addresses = np.r_[np.arange(7), [self.model.joint(n).qposadr.item() for n in self.names]]

    @lru_cache(maxsize=64)
    def clip(self, name):
        with np.load(self.paths[name], allow_pickle=False) as f:
            if f["joint_names"].tolist() != self.names or float(f["fps"]) != 30:
                raise ValueError(f"S17 关节顺序或帧率不匹配：{name}")
            return f["joint_pos"].astype(float)

    def window(self, name, start, length):
        q = self.clip(name)[start:start + length]
        if start < 0 or len(q) != length or not length:
            raise ValueError(f"S17 窗口越界：{name}")
        return q

    def attach(self, motion):
        return {**motion, "robot": self.window(motion["name"], motion["start"], len(motion["frames"])).tolist()}


class Camera:
    def __init__(self, library, width=640, height=400):
        self.library = library
        model = library.model
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 125, -13, 2.4

    def rgb(self, q):
        model = self.library.model
        self.data.qpos[self.library.addresses] = q
        mujoco.mj_forward(model, self.data)
        self.camera.lookat[:] = [q[0], q[1], .58]
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render()

    def jpeg(self, q):
        output = io.BytesIO()
        Image.fromarray(self.rgb(q)).save(output, format="JPEG", quality=84)
        return output.getvalue()


def aligned(q, previous):
    q = q.copy()
    r = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    def heading(rot):
        forward = rot.as_matrix()[..., :, 0]
        return np.arctan2(forward[..., 1], forward[..., 0])
    prior = Rotation.from_quat(previous[[4, 5, 6, 3]]) if previous is not None else None
    yaw = (heading(prior) if prior is not None else 0.) - heading(r[0])
    turn = Rotation.from_euler("z", yaw)
    q[:, :2] = turn.apply(np.c_[q[:, :2] - q[0, :2], np.zeros(len(q))])[:, :2]
    if previous is not None:
        q[:, :2] += previous[:2]
    r = turn * r
    if prior is not None:
        u = np.clip(np.arange(len(q)) / 6, 0., 1.)
        w = 1 - u * u * (3 - 2 * u)
        q[:, 7:] += w[:, None] * (previous[7:] - q[0, 7:])
        q[:, 2] += w * (previous[2] - q[0, 2])
        r = Rotation.from_rotvec(w[:, None] * (prior * r[0].inv()).as_rotvec()) * r
    q[:, 3:7] = r.as_quat()[:, [3, 0, 1, 2]]
    return q
