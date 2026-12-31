import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from project_tcp import camera, draw, images, project, samples


class TestProjection(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(samples(0, 100, 5), [10, 30, 50, 70, 90])
        self.assertEqual(samples(4, 7, 5), [4, 5, 6])
        self.assertEqual(samples(4, 8, 1), [6])

    def test_rotation_scale_and_distortion(self):
        k = {
            "w": 640,
            "h": 360,
            "fx": 300,
            "fy": 300,
            "cx": 320,
            "cy": 180,
            "k1": 0.1,
            "k2": 0,
            "p1": 0,
            "p2": 0,
            "k3": 0,
        }
        K, D = camera(k, 640, 480, True)
        pose = [0, 0, 1, 0, 0, 2**-0.5, 2**-0.5]
        np.testing.assert_allclose(
            project(pose, K, D, 0.1), [[320, 240], [320, 280], [290, 240], [320, 240]]
        )
        K, D = camera(k, 640, 480, False)
        pose[0] = 0.5
        np.testing.assert_allclose(project(pose, K, D, 0.1)[0], [473.75, 240])
        for xyz in ([0, 0, -1], [2, 0, 1]):
            pose[:3] = xyz
            img = np.zeros((480, 640, 3), np.uint8)
            self.assertFalse(draw(img, project(pose, K, D, 0.1), True))
            self.assertFalse(img.any())

    def test_video_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = cv2.VideoWriter(
                str(root / "test.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48)
            )
            self.assertTrue(video.isOpened())
            for i in range(12):
                video.write(np.full((48, 64, 3), i * 20, np.uint8))
            video.release()
            view = {"path": "test.mp4", "fps": 30, "frame_offset": 3}
            frames = list(images(None, root, {}, view, [0, 3, 8]))
            np.testing.assert_allclose(
                [f.mean() for f in frames], [60, 120, 220], atol=6
            )


if __name__ == "__main__":
    unittest.main()
