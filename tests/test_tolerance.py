from unittest import TestCase

import m2aia as m2
import numpy as np


class TestToleranceInPPM(TestCase):

    def test_IonImageDataset_ToleranceIsPartsPerMillion(self):
        dataset = m2.IonImageDataset([], [1000.0], tolerance=10)
        self.assertAlmostEqual(dataset.get_tolerance(1000.0), 0.01, places=9)

    def test_SpectrumDataset_SubrangeIsPartsPerMillion(self):
        # 10 ppm at m/z 1000 is +-0.01
        xs = 1000.0 + np.array([-0.02, -0.015, -0.005, 0.0, 0.005, 0.015, 0.02])
        dataset = m2.SpectrumDataset.__new__(m2.SpectrumDataset)
        self.assertEqual(dataset.find_subrange_indices(xs, 3, 10, True), (2, 5))
