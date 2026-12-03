import unittest

import numpy as np

from lesion_crc.data.preprocessing import preprocess_binary_pair
from lesion_crc.visualization.segmentation import mask_overlay


class PreprocessingTests(unittest.TestCase):
    def test_preprocesses_aligned_binary_pair(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[2:6, 2:6] = 255

        x, y = preprocess_binary_pair(image, mask, 4)

        self.assertEqual(x.shape, (3, 4, 4))
        self.assertEqual(y.shape, (4, 4))
        self.assertTrue(y.any())

    def test_rejects_misaligned_or_nonbinary_masks(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            preprocess_binary_pair(image, np.zeros((7, 8), dtype=np.uint8), 4)
        bad_mask = np.full((8, 8), 127, dtype=np.uint8)
        with self.assertRaises(ValueError):
            preprocess_binary_pair(image, bad_mask, 4)

    def test_overlay_colors_and_alignment_validation(self):
        truth = np.array([[1, 1], [0, 0]], dtype=bool)
        prediction = np.array([[1, 0], [1, 0]], dtype=bool)

        overlay = mask_overlay(truth, prediction)

        np.testing.assert_array_equal(overlay[0, 0], [46, 204, 113])
        np.testing.assert_array_equal(overlay[0, 1], [231, 76, 60])
        np.testing.assert_array_equal(overlay[1, 0], [243, 156, 18])
        with self.assertRaises(ValueError):
            mask_overlay(truth, np.zeros((3, 3), dtype=bool))


if __name__ == "__main__":
    unittest.main()
