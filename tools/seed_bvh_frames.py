"""Read sampled world-space transforms from a SEED SOMA BVH."""
import itertools

import numpy as np
from scipy.spatial.transform import Rotation


def read_frames(path, names, fps):
    nodes, parents, offsets, channels, stack = [], [], [], [], []
    width = 0
    with path.open("rb") as stream:
        for raw in stream:
            line = raw.decode().strip().split()
            if not line:
                continue
            if line[0] in ("ROOT", "JOINT", "End"):
                nodes.append(line[1] if line[0] != "End" else "_")
                parents.append(stack[-1] if stack else -1)
                offsets.append(None)
                channels.append([])
            elif line[0] == "{":
                stack.append(len(nodes) - 1)
            elif line[0] == "}":
                stack.pop()
            elif line[0] == "OFFSET":
                offsets[-1] = np.array(line[1:], dtype=float)
            elif line[0] == "CHANNELS":
                channels[-1] = list(zip(line[2:], range(width, width + len(line) - 2)))
                width += len(line) - 2
            elif line[0] == "MOTION":
                break
        count = int(next(stream).split()[-1])
        dt = float(next(stream).split()[-1])
        stride = round(1 / (dt * fps))
        if abs(dt * stride * fps - 1) > 0.001:
            raise ValueError(f"Unsupported frame time {dt}")
        values = np.fromstring(
            b" ".join(itertools.islice(stream, 0, None, stride)), sep=" "
        ).reshape(-1, width)
        if len(values) != (count + stride - 1) // stride:
            raise ValueError(f"Incomplete BVH {path}")
    positions, rotations = {}, {}
    for i, name in enumerate(nodes):
        if name not in names and name != "Root":
            continue
        parent = parents[i]
        xyz = offsets[i].copy()
        pos = np.tile(xyz, (len(values), 1))
        axes, indices = [], []
        for channel, col in channels[i]:
            axis = channel[0]
            if channel.endswith("position"):
                # SOMA exports animated local joint translations (including rest height).
                pos[:, "XYZ".index(axis)] = values[:, col]
            else:
                axes.append(axis)
                indices.append(col)
        rot = Rotation.from_euler(
            "".join(axes), values[:, indices], degrees=True
        ).as_matrix()
        if parent >= 0:
            pos = positions[parent] + (rotations[parent] @ pos[..., None])[..., 0]
            rot = rotations[parent] @ rot
        positions[i], rotations[i] = pos, rot
    return nodes, parents, positions, rotations
