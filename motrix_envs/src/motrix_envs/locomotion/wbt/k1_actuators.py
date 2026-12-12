# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Named actuator parameters from Booster's K1 BeyondMimic configuration."""

import math

MODELS = {
    # armature, natural frequency, damping ratio, torque
    "head": (0.001, 10, 2, 6.0),
    "arm": (0.001, 10, 2, 14.0),
    "hip_pitch": (0.0478125, 4, 1.5, 68.0),
    "hip_roll": (0.0339552, 4, 1.5, 43.0),
    "hip_yaw": (0.0282528, 4, 1.5, 38.3),
    "knee_pitch": (0.095625, 4, 1.0, 112.0),
    "ankle_pitch": (0.0282528 * 1.4, 4, 1.5, 38.3),
    "ankle_roll": (0.0282528 * 0.4, 4, 1.5, 38.3),
}


def motor_parameters(name):
    if "head_" in name:
        kind = "head"
    elif "shoulder_" in name or "elbow_" in name:
        kind = "arm"
    else:
        kind = name.split("_", 1)[1].removesuffix("_joint")
    inertia, freq, damping, torque = MODELS[kind]
    omega = 2 * math.pi * freq
    kp = inertia * omega**2
    kd = 2 * damping * inertia * omega
    return inertia, kp, kd, torque
