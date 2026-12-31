"""YAM bilateral FK in the calibrated top optical frame. Distances in metres."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "assets/kinematics.json").read_text())
CHAIN = [
    (np.array(t), Rotation.from_euler("xyz", r).as_matrix(), np.array(axis))
    for t, r, axis in MODEL["joints_xyz_rpy_axis"]
]
JOINTS = np.r_[0:6, 7:13]
FIELDS = ("state_unified", "action_unified", "mask_state", "mask_action")


def poses(q, camera, arm):
    """Batch T_top_from_left_base @ T_left_base_from_arm @ FK @ T_gripper_from_tcp."""
    head = np.asarray(camera["T_top_optical_from_left_base_m"])
    rot = head[:3, :3]
    xyz = head[:3, 3] - arm * (camera["spacing_mm"] / 1000) * rot[:, 1]
    for j, (t, fixed, axis) in enumerate(CHAIN):
        xyz = xyz + rot @ t
        rot = rot @ fixed @ Rotation.from_rotvec(q[:, j, None] * axis).as_matrix()
    xyz += MODEL["tcp_z_m"] * rot[:, :, 2]
    quat = Rotation.from_matrix(rot).as_quat()
    flip = (quat[1:] * quat[:-1]).sum(axis=1) < 0
    quat[1:] *= np.cumprod(np.where(flip, -1, 1))[:, None]
    return np.column_stack((xyz, quat))


def pack(arrays, camera, continuous):
    state, action, sm, am = [np.zeros_like(a, dtype=np.float32) for a in arrays]
    for src, mask, dst, valid in ((arrays[0], arrays[2], state, sm), (arrays[1], arrays[3], action, am)):
        keep = np.r_[JOINTS, 28:30]
        if not np.isin(mask[:, keep], [0, 1]).all():
            raise ValueError("Nonbinary source mask")
        valid[:, keep] = mask[:, keep]
        dst[:, keep] = np.where(valid[:, keep], src[:, keep], 0)
        if not np.isfinite(dst).all():
            raise ValueError("Nonfinite active joint or gripper")
        if np.any((dst[:, 28:30] < -1e-5) | (dst[:, 28:30] > 1 + 1e-5)):
            raise ValueError("Expected open_01 gripper")
        dst[:, 28:30] = np.clip(dst[:, 28:30], 0, 1)
    for arm in range(2):
        j = slice(7 * arm, 7 * arm + 6)
        tcp = slice(14 + 7 * arm, 21 + 7 * arm)
        ok = sm[:, j].all(axis=1)
        state[ok, tcp] = poses(state[:, j], camera, arm)[ok]
        sm[:, tcp] = ok[:, None]
        # Terminal hold. Never bridge a timestamp gap or a masked measurement.
        target = np.r_[ok[:-1] & ok[1:] & continuous, ok[-1]]
        action[:-1, tcp] = state[1:, tcp]
        action[-1, tcp] = state[-1, tcp]
        action[~target, tcp] = 0
        am[:, tcp] = target[:, None]
    return dict(zip(FIELDS, (state, action, sm, am)))
