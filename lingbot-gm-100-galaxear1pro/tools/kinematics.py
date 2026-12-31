"""R1 Pro FK. T_A_B maps points in B to A. Metres, radians, xyzw."""

import json
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
TCP = json.loads((ROOT / "assets/tcp_frame.json").read_text())
JOINTS = {j.get("name"): j for j in ElementTree.parse(ROOT / "assets/r1.urdf").findall("joint")}


def vector(s):
    return np.fromstring(s, sep=" ")


def origin(name):
    node = JOINTS[name].find("origin")
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", vector(node.get("rpy"))).as_matrix()
    m[:3, 3] = vector(node.get("xyz"))
    return m


def head_tcp(arms, camera):
    optical = np.asarray(camera["T_optical_torso_link4"])
    result = {}
    for j, side in enumerate(("left", "right")):
        T = np.broadcast_to(origin(side + "_arm_base_joint"), (len(arms), 4, 4)).copy()
        for k in range(1, 8):
            name = f"{side}_arm_joint{k}"
            T = T @ origin(name)
            ax = vector(JOINTS[name].find("axis").get("xyz"))
            T[:, :3, :3] = (
                T[:, :3, :3] @ Rotation.from_rotvec(arms[:, 7 * j + k - 1, None] * ax).as_matrix()
            )
        T = optical @ T @ origin(side + "_gripper_joint") @ np.array(TCP["T_gripper_tcp"])
        q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))[:, None]
        result[side + "_tcp"] = np.column_stack([T[:, :3, 3], q])
    return result
