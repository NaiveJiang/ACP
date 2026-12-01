"""Display poses and trajectories produced by the S17 C++ controller."""
from bisect import bisect_right
import ctypes as C
import os

import mujoco
import numpy as np


class NativePlayback:
    def __init__(self, library, scene, catalogue, robot, clips):
        self.robot = robot
        self.crossover_steering = None
        self.catalogue = catalogue
        self.names = [name for name, _ in clips]
        self.ends = np.cumsum([count for _, count in clips]).tolist()
        self.dt = 1./60
        self.cadence = 6
        self.stepper_reanchors = 0
        self.velocity = np.zeros(robot.model.nv)
        self.library = C.CDLL(str(library))
        double_pointer = C.POINTER(C.c_double)
        signatures = {
            "s17_search_create": (C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_int),
                                  C.POINTER(C.c_char), C.c_size_t),
            "s17_search_destroy": (None, C.c_void_p),
            "s17_search_gamepad": (None, C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_int, C.c_int, C.c_float),
            "s17_search_velocity": (None, C.c_void_p, C.c_float, C.c_float, C.c_float, C.c_int),
            "s17_reference_step": (None, C.c_void_p, C.c_float, C.c_float, C.c_float),
            "s17_reference_forecast": (None, C.c_void_p, C.c_float, C.c_float, C.c_float,
                                       C.c_int, double_pointer),
            "s17_search_snapshot": (None, C.c_void_p, C.POINTER(C.c_int), double_pointer,
                                    double_pointer, double_pointer, double_pointer),
        }
        if hasattr(self.library, "s17_search_body_velocity"):
            signatures["s17_search_body_velocity"] = (None, C.c_void_p, C.c_float, C.c_float, C.c_float, C.c_float)
        if hasattr(self.library, "s17_search_heading"):
            signatures["s17_search_heading"] = (None, C.c_void_p, C.c_float, C.c_float, C.c_float, C.c_float)
        if hasattr(self.library, "s17_turnaround_active"):
            signatures["s17_turnaround_active"] = (C.c_int, C.c_void_p)
        if hasattr(self.library, "s17_virtual_root"):
            signatures["s17_virtual_root"] = (None, C.c_void_p, double_pointer)
        if hasattr(self.library, "s17_local_plan"):
            signatures["s17_local_plan"] = (None,C.c_void_p,double_pointer)
        if hasattr(self.library, "s17_search_anchor"):
            signatures["s17_search_anchor"] = (None, C.c_void_p, double_pointer, double_pointer)
        for name, (result, *arguments) in signatures.items():
            function = getattr(self.library, name)
            function.restype, function.argtypes = result, arguments
        frames = C.c_int()
        error = C.create_string_buffer(1024)
        self.handle = self.library.s17_search_create(os.fsencode(scene), os.fsencode(catalogue),
                                                     C.byref(frames), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode(errors="replace") or "C++ matcher initialization failed")
        expected_frames = self.ends[-1] if self.ends else 0
        if frames.value != expected_frames:
            self.close()
            raise ValueError(f"C++ matcher loaded {frames.value} frames, expected {expected_frames}")
        self.result = (C.c_int*2)()
        self.pose_buffer = (C.c_double*robot.model.nq)()
        self.origin_buffer = (C.c_double*2)()
        self.path_buffer = (C.c_double*24)()
        self.command_buffer = (C.c_double*4)()
        self.pose = np.ctypeslib.as_array(self.pose_buffer)
        self.trajectory_origin = np.ctypeslib.as_array(self.origin_buffer)
        self.paths = np.ctypeslib.as_array(self.path_buffer).reshape(2, 3, 4)
        self.command = np.ctypeslib.as_array(self.command_buffer)[:3]
        self._read_state()
        robot.data.qpos[:] = self.pose
        mujoco.mj_forward(robot.model, robot.data)

    @property
    def frame(self):
        return self.result[0]

    @property
    def switches(self):
        return self.result[1]

    @property
    def clip_name(self):
        return self.names[bisect_right(self.ends, self.frame)]

    @property
    def target_heading(self):
        return self.command_buffer[3]

    def _read_state(self):
        self.library.s17_search_snapshot(self.handle, self.result, self.pose_buffer,
                                         self.origin_buffer, self.path_buffer, self.command_buffer)

    def step(self, command, *, gamepad_input=None, hold_heading=False, heading_goal=None, body_yaw=None):
        previous = self.pose.copy()
        if heading_goal is not None:
            if not hasattr(self.library, "s17_search_heading"):
                raise RuntimeError("Heading targets require the bundled S17 matcher. Unset S17_REFERENCE_SOURCE.")
            self.library.s17_search_heading(self.handle, *command[:2], *heading_goal)
        elif body_yaw is not None:
            if not hasattr(self.library, "s17_search_body_velocity"):
                raise RuntimeError("Body velocity requires the bundled S17 matcher. Unset S17_REFERENCE_SOURCE.")
            self.library.s17_search_body_velocity(self.handle, *command, body_yaw)
        elif gamepad_input is None:
            self.library.s17_search_velocity(self.handle, *command, hold_heading)
        else:
            axes, walk, orbit, camera_yaw = gamepad_input
            self.library.s17_search_gamepad(self.handle, (C.c_float*4)(*axes), walk, orbit, hold_heading, camera_yaw)
        self._read_state()
        if body_yaw is not None and self.crossover_steering is None:
            from .crossover_steering import CrossoverSteering
            self.crossover_steering = CrossoverSteering(self.robot, self.catalogue)
        if self.crossover_steering is not None:
            drive = command[:2] if body_yaw is not None else None
            self.crossover_steering.apply(self.pose, bisect_right(self.ends, self.frame), drive)
        mujoco.mj_differentiatePos(self.robot.model, self.velocity, self.dt, previous, self.pose)
        data = self.robot.data
        data.qpos[:] = self.pose
        data.qvel[:] = self.velocity
        data.time += self.dt
        mujoco.mj_forward(self.robot.model, data)

    def turnaround_active(self):
        return bool(self.library.s17_turnaround_active(self.handle))

    def virtual_root(self):
        values = np.empty(9, dtype=np.float64)
        self.library.s17_virtual_root(self.handle, values.ctypes.data_as(C.POINTER(C.c_double)))
        return values

    def local_plan(self):
        values = np.empty(12, dtype=np.float64)
        self.library.s17_local_plan(self.handle, values.ctypes.data_as(C.POINTER(C.c_double)))
        return values

    def anchor(self, previous, current):
        poses = np.ascontiguousarray([previous,current],dtype=np.float64)
        if poses.shape != (2,self.robot.model.nq) or not np.isfinite(poses).all():
            raise ValueError("Expected two finite S17 poses one matcher tick apart")
        ptr = C.POINTER(C.c_double)
        self.library.s17_search_anchor(self.handle,poses[0].ctypes.data_as(ptr),poses[1].ctypes.data_as(ptr))
        if self.crossover_steering is not None:
            self.crossover_steering.shift.fill(0)
        self._read_state()
        if not np.allclose(self.pose[:3],current[:3],atol=1e-5):
            raise RuntimeError("Native MM anchor lost the student root")

    def trajectories(self, command, heading_target):
        return [(path[:, :2], path[:, 2:]) for path in self.paths]

    def advance_reference(self, command, steps):
        for _ in range(steps):
            self.library.s17_reference_step(self.handle, *command)

    def forecast_reference(self, command, steps):
        poses = np.empty((steps+1, self.robot.model.nq), dtype=np.float64)
        self.library.s17_reference_forecast(self.handle, *command, steps,
                                            poses.ctypes.data_as(C.POINTER(C.c_double)))
        return poses

    def close(self):
        if self.handle:
            self.library.s17_search_destroy(self.handle)
            self.handle = None


class NativeTrackerPlayback(NativePlayback):
    """Classic robot-gamepad matcher as a rolling reference for the S17 policy."""

    def __init__(self, *args, **kwargs):
        from .crossover_steering import CrossoverSteering

        super().__init__(*args, **kwargs)
        self.library.s17_robot_reset.argtypes = [C.c_void_p]
        self.library.s17_robot_reset.restype = None
        self.library.s17_robot_forecast.argtypes = [
            C.c_void_p, C.c_double, C.c_double, C.c_int, C.c_float, C.c_float, C.c_float,
            C.c_int, C.POINTER(C.c_double), C.POINTER(C.c_int)]
        self.library.s17_robot_forecast.restype = None
        self.crossover_steering = CrossoverSteering(self.robot, self.catalogue)
        self.reset()

    def reset(self):
        from .motion_matching import heading

        self.library.s17_robot_reset(self.handle)
        self._read_state()
        self.yaw = float(heading(self.pose[3:7]))
        self.crossover_steering.shift.fill(0)
        self.cached_key = None
        self.cached = np.empty((0, len(self.pose)))

    def drive(self, command):
        from .learned_motion import BoundedHeadingCommand

        if isinstance(command, BoundedHeadingCommand):
            return (*command.drive, 0., command.heading)
        return (*command, None)

    def advance_reference(self, command, steps):
        from .motion_matching import heading

        key = self.drive(command)
        vx, vy, wz, goal = key
        for _ in range(steps):
            raw = float(heading(self.pose[3:7]))
            options = {"body_yaw": raw} if goal is None else {"heading_goal": (raw, goal-self.yaw)}
            self.step((vx, vy, wz), **options)
            self.yaw += np.angle(np.exp(1j*(float(heading(self.pose[3:7]))-self.yaw)))
        if steps:
            self.cached = self.cached[steps:] if self.cached_key == key else self.cached[:0]

    def forecast_reference(self, command, steps):
        if not steps:
            return self.pose[None].copy()
        key = self.drive(command)
        if key != self.cached_key or len(self.cached) < steps + 1:
            vx, vy, wz, goal = key
            # Amortize lookahead while the joystick is held steady.
            n = steps + 12
            poses = np.empty((n+1, len(self.pose)))
            poses[0] = self.pose
            frames = np.empty(n, dtype=np.int32)
            self.library.s17_robot_forecast(self.handle, self.yaw, goal or 0., goal is not None,
                vx, vy, wz, n, poses[1:].ctypes.data_as(C.POINTER(C.c_double)),
                frames.ctypes.data_as(C.POINTER(C.c_int)))
            steering = self.crossover_steering
            shift = steering.shift.copy()
            try:
                for frame, pose in zip(frames, poses[1:], strict=True):
                    steering.apply(pose, bisect_right(self.ends, frame), (vx, vy) if goal is None else None)
            finally:
                steering.shift[:] = shift
            self.cached, self.cached_key = poses, key
        return self.cached[:steps+1]
