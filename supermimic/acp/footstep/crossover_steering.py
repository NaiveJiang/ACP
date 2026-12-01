"""Steer crossover strides between recorded directions in the kinematic player."""
from pathlib import Path

import mujoco
import numpy as np

from .motion_matching import FOOT_OFFSET, heading, rotate


class CrossoverSteering:
    def __init__(self, robot, catalogue):
        self.robot = robot
        self.data = mujoco.MjData(robot.model)
        self.directions = {}
        catalogue = Path(catalogue)
        for index, filename in enumerate(catalogue.read_text().splitlines()):
            if not Path(filename).parent.name.startswith("crossover_"):
                continue
            root = np.loadtxt(catalogue.parent/filename, delimiter=",", skiprows=1, usecols=range(1, 8))
            velocity = rotate(np.diff(root[:, :2], axis=0), -heading(root[:-1, 3:7]))
            vx, vy = velocity.mean(axis=0)
            self.directions[index] = np.arctan2(vy, vx)
        ids = np.array([[robot.model.joint(f"leg_{side}{i}_joint").id for i in range(1, 7)]
                        for side in "lr"])
        self.qpos = robot.model.jnt_qposadr[ids]
        self.dofs = robot.model.jnt_dofadr[ids]
        self.limits = robot.model.jnt_range[ids]
        self.shift = np.zeros((2, 2))

    def apply(self, pose, clip, drive):
        desired = np.zeros_like(self.shift)
        steer = clip in self.directions and drive is not None and np.linalg.norm(drive) > .04
        if not steer and np.max(np.abs(self.shift)) < .0001:
            self.shift.fill(0)
            return
        model, data = self.robot.model, self.data
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        feet = self.robot.feet
        rotation = data.xmat[feet].copy().reshape(2, 3, 3)
        targets = data.xpos[feet] + rotation @ FOOT_OFFSET
        yaw = float(heading(pose[3:7]))
        if steer:
            delta = np.arctan2(drive[1], drive[0]) - self.directions[clip]
            # Rotate the excursion about each foot's nominal stance, preserving stance width.
            local = rotate(targets[:, :2] - pose[:2], -yaw) - [[0., .09], [0., -.09]]
            # A reversed stick may arrive a few ticks before the matcher changes clips.
            if np.cos(delta) > .5:
                desired = rotate(local, delta) - local
        self.shift += .22 * (desired - self.shift)
        targets[:, :2] += rotate(self.shift, yaw)
        jp = np.empty((3, model.nv))
        jr = np.empty_like(jp)
        for _ in range(6):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            largest = 0.
            for j, body in enumerate(feet):
                current = data.xmat[body].reshape(3, 3)
                center = data.xpos[body] + current @ FOOT_OFFSET
                error = targets[j] - center
                # Also preserve the reference sole orientation and lift height.
                angular = .5 * np.cross(current.T, rotation[j].T).sum(axis=0)
                largest = max(largest, np.linalg.norm(error), .12*np.linalg.norm(angular))
                mujoco.mj_jac(model, data, jp, jr, center, body)
                jac = np.vstack((jp[:, self.dofs[j]], .12*jr[:, self.dofs[j]]))
                dq = np.linalg.solve(jac.T @ jac + .0004*np.eye(6), jac.T @ np.r_[error, .12*angular])
                cols = self.qpos[j]
                data.qpos[cols] = np.clip(data.qpos[cols] + np.clip(dq, -.15, .15),
                                          self.limits[j,:,0], self.limits[j,:,1])
            if largest < .0005:
                break
        pose[self.qpos] = data.qpos[self.qpos]
