import unittest

import numpy as np

from lesion_crc.app_backend import crc_thresholds, segmentation_metrics, size_group


class AppBackendTests(unittest.TestCase):
    def test_empty_size_group_uses_full_mask_fallback(self):
        counts = np.full((2, 201), 10, dtype=np.int64)
        groups = np.array(["small", "medium"])

        thresholds = crc_thresholds(counts, groups, 0.05)

        large = thresholds["size_wise"]["large"]
        self.assertEqual(large["n_cal"], 0)
        self.assertEqual(large["threshold"], 0.0)
        self.assertEqual(large["corrected_risk"], 1.0)
        self.assertTrue(large["full_mask_fallback"])

    def test_size_group_boundaries_follow_project_protocol(self):
        self.assertEqual(size_group(0.099), "small")
        self.assertEqual(size_group(0.10), "medium")
        self.assertEqual(size_group(0.30), "large")

    def test_metrics_are_defined_for_nonempty_lesion_and_background(self):
        truth = np.array([[True, True], [False, False]])
        prediction = np.array([[True, False], [True, False]])

        metrics = segmentation_metrics(truth, prediction)

        self.assertEqual(metrics["missed_area_pct"], 50.0)
        self.assertEqual(metrics["extra_background_pct"], 50.0)
        self.assertEqual(metrics["dice"], 0.5)


if __name__ == "__main__":
    unittest.main()
