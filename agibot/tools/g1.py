"""Batch G1 kinematics. T_A_B maps coordinates in B into A. Units are m and rad."""
from pathlib import Path
from xml.etree import ElementTree as ET

import json
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "assets/g1/G1_120s.urdf"
JOINTS = {j.find("child").get("link"): j for j in ET.parse(URDF).findall("joint")}


def invert(T):
    out = np.zeros_like(T)
    out[..., :3, :3] = T[..., :3, :3].swapaxes(-1, -2)
    out[..., :3, 3] = -(out[..., :3, :3] @ T[..., :3, 3:4])[..., 0]
    out[..., 3, 3] = 1
    return out


def chain(ancestor, link, values, n):
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    while link != ancestor:
        joint = JOINTS[link]
        origin = joint.find("origin")
        base = np.eye(4)
        base[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        base[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        kind = joint.get("type")
        if kind != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            v = values[joint.get("name")][:, None] * axis
            motion = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
            if kind == "prismatic":
                motion[:, :3, 3] = v
            elif kind == "revolute":
                motion[:, :3, :3] = Rotation.from_rotvec(v).as_matrix()
            else:
                raise ValueError(kind)
            T = motion @ T
        T = base @ T
        link = joint.find("parent").get("link")
    return T


def joints(arms, head, waist=None):
    values = {f"arm_{side}_joint{i+1}": arms[:, start+i]
              for side, start in (("l", 0), ("r", 7)) for i in range(7)}
    values.update(head_joint1=head[:, 0], head_joint2=head[:, 1])
    if waist is not None:
        values.update(body_joint1=waist[:, 1], body_joint2=waist[:, 0])
    return values


def mount_optical(pose):
    # SAPIEN camera axes forward, left, up. Optical axes right, down, forward.
    q = np.asarray(pose["q"], dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-4:
        raise ValueError("Invalid wxyz")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q[[1,2,3,0]]).as_matrix() @ np.array([[0,0,1],[-1,0,0],[0,-1,0]])
    T[:3, 3] = pose["p"]
    if not np.isfinite(T).all():
        raise ValueError("Invalid mount")
    return T


def head_centers(arms, head, pose):
    """Return only gripper center links in the right-handed head optical frame."""
    n = len(arms)
    if arms.shape != (n, 14) or head.shape != (n, 2):
        raise ValueError("Expected 14 arm and 2 head angles")
    if not (np.isfinite(arms).all() and np.isfinite(head).all()):
        raise ValueError("Non-finite joint values")
    v = joints(arms, head)
    camera_from_body = invert(chain("body_link2", "head_link2", v, n) @ mount_optical(pose))
    out = {}
    for side in ("l", "r"):
        link = f"gripper_{side}_center_link"
        T = camera_from_body @ chain("body_link2", link, v, n)
        R = T[:, :3, :3]
        if not np.allclose(np.linalg.det(R), 1.0, atol=1e-7):
            raise ValueError("Improper rotation")
        quat = Rotation.from_matrix(R).as_quat()
        # Keep the quaternion signs continuous within each episode.
        signs = np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1., 1.)
        quat[1:] *= np.cumprod(signs)[:, None]
        out[link] = np.column_stack([T[:, :3, 3], quat])
    return out


TCP = json.loads((URDF.parent/'tcp_frame.json').read_text())


def head_tcp(arms, head, pose):
    """Rigid closed-tip poses mapped from each arm flange to the head optical frame."""
    n = len(arms)
    if arms.shape!=(n,14) or head.shape!=(n,2) or not np.isfinite(arms).all() or not np.isfinite(head).all():
        raise ValueError("Invalid arm or head angles")
    v = joints(arms,head)
    optical_from_body = invert(chain("body_link2","head_link2",v,n) @ mount_optical(pose))
    out = {}
    for name,frame in TCP['transforms'].items():
        T = optical_from_body @ chain("body_link2",frame['flange'],v,n) @ np.array(frame['T_flange_tcp'])
        R = T[:,:3,:3]
        if not (np.allclose(np.linalg.det(R),1.0,atol=1e-7,rtol=0)
                and np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-7,rtol=0)):
            raise ValueError("Invalid TCP frame")
        q = Rotation.from_matrix(R).as_quat()
        q[1:] *= np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
        out[name] = np.column_stack([T[:,:3,3],q])
    return out
