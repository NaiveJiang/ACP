"""Height of the RoBan S17 foot collision meshes above a flat floor."""

import mujoco
import numpy as np


class SoleClearance:
    def __init__(self, robot):
        self.model = robot.model
        self.data = mujoco.MjData(self.model)
        self.root_z = robot.root + 2
        self.meshes = []
        for body in robot.feet:
            first = self.model.body_geomadr[body]
            sole = []
            for geom in range(first, first + self.model.body_geomnum[body]):
                m = self.model
                if not (m.geom_contype[geom] or m.geom_conaffinity[geom]):
                    continue
                if m.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    raise ValueError("Expected S17 foot collision meshes")
                mesh = m.geom_dataid[geom]
                start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                sole.append((geom, m.mesh_vert[start:start + count]))
            if not sole:
                raise ValueError("Missing foot collision geometry")
            self.meshes.append(sole)

    def heights(self, pose):
        self.data.qpos[:] = pose
        mujoco.mj_kinematics(self.model, self.data)
        return np.array([
            min(self.data.geom_xpos[geom, 2] + (vertices @ self.data.geom_xmat[geom, 6:9]).min()
                for geom, vertices in sole)
            for sole in self.meshes
        ])

    def place_above_floor(self, pose):
        height = self.heights(pose).min()
        if height >= 0.:
            return pose
        corrected = pose.copy()
        corrected[self.root_z] -= height
        return corrected


class PlatformSoleClearance:
    """Exact flat-floor clearance of the two cylinders and box on each S17 foot."""

    def __init__(self):
        from ..roban import get_spec

        self.model = get_spec(primitive_soles=True).compile()
        self.data = mujoco.MjData(self.model)
        self.geoms = np.array([[self.model.geom(f"leg_{side}6_link_collision{i}").id
                                for i in (1, 2, 3)] for side in "lr"])
        self.size = self.model.geom_size[self.geoms]
        self.feet = self.model.geom_bodyid[self.geoms[:, 0]]
        types = self.model.geom_type[self.geoms]
        self.cylinders = types == mujoco.mjtGeom.mjGEOM_CYLINDER
        if not (self.cylinders | (types == mujoco.mjtGeom.mjGEOM_BOX)).all():
            raise ValueError("Unexpected S17 sole geometry")

    def heights(self, poses):
        return self.measure(poses)[0]

    def measure(self, poses):
        from .motion_matching import FOOT_OFFSET
        centers = np.empty((len(poses), 2, 2))
        positions = np.empty((len(poses), 2, 3))
        vertical = np.empty((*positions.shape, 3))
        for i, pose in enumerate(poses):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            centers[i] = (self.data.xpos[self.feet] + self.data.xmat[self.feet].reshape(2, 3, 3) @ FOOT_OFFSET)[:, :2]
            positions[i] = self.data.geom_xpos[self.geoms, 2]
            vertical[i] = self.data.geom_xmat[self.geoms, 6:9]
        cylinder = self.size[..., 0]*np.linalg.norm(vertical[..., :2], axis=-1) + self.size[..., 1]*abs(vertical[..., 2])
        extent = np.where(self.cylinders, cylinder, (abs(vertical)*self.size).sum(-1))
        return (positions-extent).min(axis=-1), centers

class SwingClearanceCost:
    """Differentiable flat-floor clearance for S17 single-support reference steps."""

    def __init__(self, kin):
        import torch
        from ...rotations import quat_to_mat

        sole = PlatformSoleClearance()
        model, geoms = sole.model, sole.geoms
        tracked = [kin.body_names[i] for i in kin.tracked_idx]
        self.feet = [tracked.index(model.body(int(i)).name) for i in sole.feet]
        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=kin.device)
        self.offset = tensor(model.geom_pos[geoms])
        self.rotation = quat_to_mat(tensor(model.geom_quat[geoms]))
        self.size = tensor(sole.size)
        self.cylinders = torch.as_tensor(sole.cylinders, device=kin.device)

    def heights(self, positions, rotations):
        import torch

        up = rotations[..., self.feet, 2, :].unsqueeze(-2)
        center_z = positions[..., self.feet, 2, None] + (up * self.offset).sum(-1)
        vertical = (up.unsqueeze(-2) @ self.rotation).squeeze(-2)
        cylinder = (self.size[..., 0] * torch.linalg.vector_norm(vertical[..., :2], dim=-1)
                    + self.size[..., 1] * vertical[..., 2].abs())
        extent = torch.where(self.cylinders, cylinder, (vertical.abs() * self.size).sum(-1))
        return (center_z - extent).amin(-1)

    def __call__(self, bp, bR, ref_bp, ref_bR):
        import torch

        ref = self.heights(ref_bp, ref_bR)
        actual = self.heights(bp, bR)
        swing = (ref > 0.02) & (ref.flip((-1,)) < 0.02)
        shortfall = (ref - actual - 0.005).clamp_min(0) / 0.03
        cost = torch.nn.functional.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), reduction="none")
        return (cost * swing).sum(-1)
