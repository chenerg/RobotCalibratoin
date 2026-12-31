"""Forward kinematics for the RoboTwin ALOHA-AgileX arms."""

import numpy as np

# RoboTwin assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf
# xyz (metres), fixed rpy (radians), joint axis. fl and fr share this chain.
BASE = [([.2305, .297, .782], .02), ([.2315, -.3063, .781], .01)]
CHAIN = [
    ([0, 0, .058], [0, 0, 0], [0, 0, 1]),
    ([.025013, .00060169, .042], [0, 0, 0], [0, 1, 0]),
    ([-.26396, .0044548, 0], [-3.1416, 0, -.015928], [0, 1, 0]),
    ([.246, -.00025, -.06], [0, 0, 0], [0, 1, 0]),
    ([.06775, .0015, -.0855], [0, 0, -.015928], [0, 0, 1]),
    ([.03095, 0, .0855], [-3.1416, 0, 0], [1, 0, 0]),
]
HEAD_FROM_WORLD = np.array([[1, 0, 0, .032], [0, -.8, -.6, .45], [0, .6, -.8, 1.35]])
# Both fingertips at x = .08457 + .071. Wrist camera on link6 +Z side.
TIP = np.array([.15557, -.0000015, 0])
LINK_FROM_TOOL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def fk(q, arm, pose):
    from scipy.spatial.transform import Rotation as R
    base, yaw = BASE[arm]
    p = np.asarray(base)
    r = R.from_euler('z', yaw)
    for k, (xyz, rpy, axis) in enumerate(CHAIN):
        p = p + r.apply(xyz)
        r = r * R.from_euler('xyz', rpy) * R.from_rotvec(q[:, k, None] * axis)
    if pose == 'head-tip':
        world = R.from_euler('z', np.pi / 2)
        optical = R.from_matrix(HEAD_FROM_WORLD[:, :3])
        p = optical.apply(world.apply(p + r.apply(TIP)) + [0, -.65, 0]) + HEAD_FROM_WORLD[:, 3]
        r = optical * world * r * R.from_matrix(LINK_FROM_TOOL)
    elif pose != 'base-link6':
        raise ValueError(pose)
    return np.column_stack((p, r.as_quat()))
