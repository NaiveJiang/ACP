"""Show a simulated full-body rollout next to its reference in MuJoCo."""

import threading
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import torch

from ..rotations import mat_to_quat
from .motion import CONTROL_DT
from .render import scene_xml


class ReferenceViewer:
    def __init__(self, motion, boxes, *, primitive_soles=False, reference_only=False, xml=None):
        if xml is None:
            xml = scene_xml(boxes, primitive_soles=primitive_soles, show_ghost=not reference_only)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.motion = motion
        self.paused = False
        self.last_frame_time = None

    def key_callback(self, key):
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused

    def __enter__(self):
        before_launch = set(threading.enumerate())
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data, key_callback=self.key_callback)
        self.render_threads = set(threading.enumerate()) - before_launch
        with self.viewer.lock():
            self.viewer.cam.distance = 3.2
            self.viewer.cam.elevation = -15.
            self.viewer.cam.azimuth = 135.
        return self

    def __exit__(self, *exc):
        self.viewer.close()
        # Wait for the passive viewer to release GLFW before interpreter shutdown.
        for thread in self.render_threads:
            thread.join(timeout=5.)

    def show(self, state, frame, *, follow_reference=False, time_s=None):
        def coordinates(sample):
            p, rotation, _, _, joints, _ = sample
            return torch.cat((p[0], mat_to_quat(rotation)[0], joints[0]))

        physical = coordinates(state)
        reference = coordinates(self.motion.ref_state(frame))
        pose = torch.cat((physical, reference)).cpu().numpy()
        if time_s is None:
            clip = self.motion.clip_id[frame]
            time_s = int((frame-self.motion.clip_start[clip])[0]) * CONTROL_DT
        target = pose[len(physical):] if follow_reference else pose
        return self.show_pose(pose, time_s, camera_target=target)

    def show_reference(self, state, reference, time_s, *, follow_reference=False):
        position, rotation, _, _, joints, _ = state
        q = np.concatenate((position[0].cpu().numpy(), mat_to_quat(rotation)[0].cpu().numpy(),
                            joints[0].cpu().numpy()))
        return self.show_pose(np.concatenate((q, reference)), time_s,
                              camera_target=reference if follow_reference else q)

    def show_pose(self, pose, time_s, *, camera_target=None):
        frame_start = time.monotonic()
        if self.last_frame_time is not None:
            deadline = self.last_frame_time + CONTROL_DT
            time.sleep(max(0., deadline - frame_start))
            frame_start = max(frame_start, deadline)
        if not self.viewer.is_running():
            return False
        with self.viewer.lock():
            self.data.qpos[:] = pose
            self.data.time = time_s
            if camera_target is None:
                camera_target = pose
            self.viewer.cam.lookat[:] = (*camera_target[:2], .6)
            mujoco.mj_kinematics(self.model, self.data)
        self.viewer.sync()
        self.last_frame_time = frame_start
        while self.paused and self.viewer.is_running():
            self.viewer.sync()
            time.sleep(.02)
            self.last_frame_time = time.monotonic()
        return self.viewer.is_running()

    def wait_until_closed(self):
        while self.viewer.is_running():
            self.viewer.sync()
            time.sleep(.02)
