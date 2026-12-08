"""Roban S2.2 motor torque-speed measurements."""

import math

_RPM_TO_RAD_S = 2.0 * math.pi / 60.0

# Measured one-quadrant output-shaft curves. Speeds are output rpm converted
# to joint rad/s. Torque values are the measured output-shaft Nm, not ratios
# of effort_limit_sim. Ankle joints are clipped per motor through the parallel
# ankle transmission instead, see ROBAN_S22_ANKLE_MOTOR_CURVE.
ROBAN_S22_TORQUE_SPEED_CURVES = {
  "leg_[l,r][124]_joint": [
    (0.0, 128.0),
    (70.0 * _RPM_TO_RAD_S, 128.0),
    (80.0 * _RPM_TO_RAD_S, 114.0),
    (90.0 * _RPM_TO_RAD_S, 94.0),
    (100.0 * _RPM_TO_RAD_S, 59.3),
    (110.0 * _RPM_TO_RAD_S, 22.0),
    (120.0 * _RPM_TO_RAD_S, 5.0),
    (130.0 * _RPM_TO_RAD_S, 1.5),
    (140.0 * _RPM_TO_RAD_S, 0.0),
  ],
  "leg_[l,r]3_joint": [
    (0.0, 53.0),
    (30.0 * _RPM_TO_RAD_S, 53.0),
    (40.0 * _RPM_TO_RAD_S, 49.8),
    (50.0 * _RPM_TO_RAD_S, 45.9),
    (60.0 * _RPM_TO_RAD_S, 42.1),
    (70.0 * _RPM_TO_RAD_S, 38.1),
    (80.0 * _RPM_TO_RAD_S, 34.0),
    (90.0 * _RPM_TO_RAD_S, 25.2),
    (100.0 * _RPM_TO_RAD_S, 9.1),
    (110.0 * _RPM_TO_RAD_S, 0.0),
  ],
  "zarm_[l,r]1_joint": [
    (0.0, 18.6),
    (50.0 * _RPM_TO_RAD_S, 18.6),
    (60.0 * _RPM_TO_RAD_S, 17.1),
    (70.0 * _RPM_TO_RAD_S, 15.7),
    (80.0 * _RPM_TO_RAD_S, 13.6),
    (90.0 * _RPM_TO_RAD_S, 12.5),
    (100.0 * _RPM_TO_RAD_S, 11.5),
    (110.0 * _RPM_TO_RAD_S, 9.9),
    (120.0 * _RPM_TO_RAD_S, 7.8),
    (130.0 * _RPM_TO_RAD_S, 5.4),
    (140.0 * _RPM_TO_RAD_S, 3.8),
    (150.0 * _RPM_TO_RAD_S, 1.9),
    (158.0 * _RPM_TO_RAD_S, 0.0),
  ],
  "zarm_[l,r][234]_joint": [
    (0.0, 29.1),
    (115.0 * _RPM_TO_RAD_S, 29.1),
    (125.0 * _RPM_TO_RAD_S, 22.8),
    (135.0 * _RPM_TO_RAD_S, 17.1),
    (145.0 * _RPM_TO_RAD_S, 12.3),
    (155.0 * _RPM_TO_RAD_S, 7.24),
    (165.0 * _RPM_TO_RAD_S, 0.0),
  ],
}

# Single ankle motor (motorevo 4315, ratio 36) output-shaft curve. Each of the
# two motors of an ankle is clipped against it in motor space. The measured
# 29.1 Nm curve shape is rescaled to a 31 Nm single-motor peak.
_ANKLE_MOTOR_PEAK = 31.0
# Absolute operating cap at each ankle motor output shaft. Keep the measured
# curve unchanged: driving uses min(this cap, the speed-dependent envelope).
ROBAN_S22_ANKLE_MOTOR_TORQUE_LIMIT = 29.0
_ANKLE_MOTOR_SCALE = _ANKLE_MOTOR_PEAK / 29.1
ROBAN_S22_ANKLE_MOTOR_CURVE = [
  (0.0, _ANKLE_MOTOR_PEAK),
  (115.0 * _RPM_TO_RAD_S, _ANKLE_MOTOR_PEAK),
  (125.0 * _RPM_TO_RAD_S, 22.8 * _ANKLE_MOTOR_SCALE),
  (135.0 * _RPM_TO_RAD_S, 17.1 * _ANKLE_MOTOR_SCALE),
  (145.0 * _RPM_TO_RAD_S, 12.3 * _ANKLE_MOTOR_SCALE),
  (155.0 * _RPM_TO_RAD_S, 7.24 * _ANKLE_MOTOR_SCALE),
  (165.0 * _RPM_TO_RAD_S, 0.0),
]

ROBAN_S22_PARALLEL_ANKLE_JOINTS = {
  "left": ("leg_l5_joint", "leg_l6_joint"),
  "right": ("leg_r5_joint", "leg_r6_joint"),
}
