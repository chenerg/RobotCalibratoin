"""Local geometry and packing checks. No mounted source required."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from convert import CAMERAS, align, inventory, pack
from kinematics import TCP, origin


class Conversion(unittest.TestCase):
    def test_inventory(self):
        groups = inventory()
        self.assertEqual(
            sum(
                n - abs(CAMERAS[t]["state_minus_video_frames"])
                for t, eps in groups.items()
                for n in eps.values()
            ),
            7951185,
        )
        self.assertTrue(all(len(g) >= 3 for g in groups.values()))

    def test_alignment(self):
        for lag in range(-12, 13):
            s, v, n = align(50, lag)
            self.assertEqual(s - v, lag)
            self.assertEqual(max(s, v) + n, 50)
            self.assertEqual(min(s, v), 0)

    def test_closed_frame(self):
        T = np.array(TCP["T_gripper_tcp"])
        for side in ("left", "right"):
            tips = [
                origin(side + "_gripper_finger_joint" + str(k)) @ np.r_[xyz, 1]
                for k, xyz in enumerate(TCP["tip_in_finger_m"], 1)
            ]
            np.testing.assert_allclose(T[:, 3], np.mean(tips, axis=0), atol=1e-9)
            np.testing.assert_allclose(np.cross(T[:3, 0], T[:3, 1]), T[:3, 2])
            self.assertLess(T[:3, 1] @ origin(side + "_D405_joint")[:3, 3], 0)
            self.assertGreater(T[:3, 2] @ T[:3, 3], 0)

    def test_action(self):
        s = np.zeros((5, 55))
        s[:, 0] = [0, 0.1, 0.2, 0.3, 0.4]
        a = s + 0.5
        sm = np.ones_like(s)
        sm[1, 0] = 0
        out = pack(s, a, sm, np.ones_like(a), CAMERAS["BM-074"], np.array([1, 1, 0, 1], bool))
        x, y = out["state_unified"], out["action_unified"]
        np.testing.assert_array_equal(y[:, 28:30], 0.5)
        np.testing.assert_allclose(y[:, :14], a[:, :14])
        np.testing.assert_array_equal(y[2, 14:28], 0)
        np.testing.assert_array_equal(out["mask_action"][0, 14:21], 0)
        np.testing.assert_array_equal(y[-1, 14:28], x[-1, 14:28])
        np.testing.assert_array_equal(y[3, 14:28], x[4, 14:28])
        for value in out.values():
            np.testing.assert_array_equal(value[:, 30:], 0)
        self.assertAlmostEqual(np.linalg.det(Rotation.from_quat(x[0, 17:21]).as_matrix()), 1)


if __name__ == "__main__":
    unittest.main()
