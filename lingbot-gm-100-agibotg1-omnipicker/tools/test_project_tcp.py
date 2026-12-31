import unittest
import numpy as np
from PIL import Image
from project_tcp import draw, project, sample


class ProjectionTest(unittest.TestCase):
    def test_projection(self):
        for h in (720,800):
            K = np.array([[640,0,640],[0,640,h/2],[0,0,1]])
            uv = project([0,0,1,0,0,0,1],K,.1)
            np.testing.assert_allclose(uv,[[640,h/2],[704,h/2],[640,h/2+64],[640,h/2]])
            img = Image.new("RGB",(1280,h))
            self.assertTrue(draw(img,uv,True))
            self.assertFalse(draw(img,project([0,0,-1,0,0,0,1],K,.1),False))
            self.assertFalse(draw(img,project([2,0,1,0,0,0,1],K,.1),False))

    def test_sampling(self):
        self.assertEqual(sample(10,16,3),[11,13,15])
        self.assertEqual(sample(5,7,10),[5,6])


if __name__=="__main__":
    unittest.main()
