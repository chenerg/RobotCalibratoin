import unittest
import numpy as np
from convert import CAMERAS, CONFIG, TCP, inventory, mount_optical, pack


class ConversionTest(unittest.TestCase):
    def test_manifest(self):
        data = inventory()
        expected = {720:(44,6331,.2561802063),800:(56,8191,.153216875)}
        tasks, episodes, z = expected[CONFIG["height"]]
        self.assertEqual((len(data),sum(map(len,data.values()))),(tasks,episodes))
        for frame in TCP["transforms"].values():
            np.testing.assert_allclose(np.array(frame["T_flange_tcp"])[:3,3],[0,0,z],atol=1e-6)
        for cam in CAMERAS.values():
            self.assertAlmostEqual(np.linalg.det(mount_optical(cam)[:3,:3]),1)

    def test_pack(self):
        s = np.zeros((4,55))
        a = s.copy()
        a[:,:14] = .3
        a[:,28:30] = [0,1]
        s[:,28:30] = [1,0]
        m = np.ones_like(s)
        head = np.zeros((4,2))
        head[:,0] = np.arange(4)*.1
        result = pack(s,a,m,m,head,next(iter(CAMERAS.values())),np.array([True,False,True]))
        x,y = result["state_unified"],result["action_unified"]
        for before, after in [(s,x),(a,y)]:
            np.testing.assert_allclose(after[:,:14],before[:,:14])
            np.testing.assert_equal(after[:,28:30],before[:,28:30])
        for value in result.values():
            np.testing.assert_equal(value[:,30:],0)
        for start in (17,24):
            np.testing.assert_allclose(np.linalg.norm(x[:,start:start+4],axis=1),1,atol=1e-6)
        self.assertFalse(np.allclose(x[0,14:28],x[1,14:28]))
        np.testing.assert_equal(y[[0,2,3],14:28],x[[1,3,3],14:28])
        np.testing.assert_equal(y[1,14:28],0)
        np.testing.assert_equal(result["mask_action"][1,14:28],0)


if __name__ == "__main__":
    unittest.main()
