import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from datasets.loco_spro import LogicalLocoTest
from loco_spro import FPR_LIMITS, logical_auc_spro


class LogicalSproTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "pushpins"
        for subset in ("good", "logical_anomalies", "structural_anomalies"):
            dest = folder / "test" / subset
            dest.mkdir(parents=True)
            Image.new("RGB", (5, 2)).save(dest / "007.png")
        self.gt = folder / "ground_truth/logical_anomalies/007"
        self.gt.mkdir(parents=True)
        # Three pixels with a relative quota floor(3 * 0.6) = 1; four with
        # an absolute quota of 3. One pixel is shared by both channels.
        self.first = np.array([[1, 1, 0, 0, 1], [0, 0, 0, 0, 0]], dtype="uint8")
        self.second = np.array([[0, 2, 2, 2, 0], [2, 0, 0, 0, 0]], dtype="uint8")
        Image.fromarray(self.first).save(self.gt / "000.png")
        Image.fromarray(self.second).save(self.gt / "001.png")
        configs = [{"pixel_value": 1, "relative_saturation": True, "saturation_threshold": 0.6},
                   {"pixel_value": 2, "relative_saturation": False, "saturation_threshold": 3}]
        (folder / "defects_config.json").write_text(json.dumps(configs))
        self.dataset = LogicalLocoTest(self.root, "pushpins")

    def test_original_channels_and_logical_split(self):
        self.assertEqual(self.dataset.anomaly_types, ["good", "logical_anomalies"])
        self.assertEqual(self.dataset[0][1], 0)
        self.assertEqual(self.dataset[1][1], 1)
        regions = list(self.dataset.regions(1))
        self.assertEqual([s for _, s in regions], [1, 3])
        np.testing.assert_array_equal(regions[0][0], self.first != 0)
        np.testing.assert_array_equal(regions[1][0], self.second != 0)

    def test_perfect_saturation_without_full_coverage(self):
        normal = np.zeros((2, 5), dtype=np.float32)
        score = normal.copy()
        score[0, 1:4] = 1
        result = logical_auc_spro(self.dataset, [normal, score])
        np.testing.assert_allclose(list(result.values()), 1)

    def test_ties_and_partial_area(self):
        # All foreground and background scores tie. The line between the
        # two achievable operating points gives normalized AUC(L) = L/2.
        result = logical_auc_spro(self.dataset, [np.ones((2, 2))] * 2)
        np.testing.assert_allclose(list(result.values()), np.array(FPR_LIMITS) / 2)

    def test_good_pixels_and_logical_background_contribute_to_fpr(self):
        normal = np.zeros((2, 5), dtype=np.float32)
        normal[0, 1] = 2
        score = np.zeros_like(normal)
        score[0, 1:4] = 1
        score[1, 1] = 2
        # Two false positives precede detection out of 10 + 4 background pixels.
        result = logical_auc_spro(self.dataset, [normal, score])
        expected = [max(0, limit - 2 / 14) / limit for limit in FPR_LIMITS]
        np.testing.assert_allclose(list(result.values()), expected)

    def test_original_masks_alongside_merged_masks(self):
        original = self.root / "pushpins/ground_truth_original/logical_anomalies/007"
        original.parent.mkdir(parents=True)
        self.gt.rename(original)
        Image.fromarray(np.maximum(self.first, self.second)).save(self.gt.with_suffix(".png"))

        dataset = LogicalLocoTest(self.root, "pushpins")
        self.assertEqual(dataset.channel_paths[1], (original / "000.png", original / "001.png"))
        regions = list(dataset.regions(1))
        np.testing.assert_array_equal(regions[0][0], self.first != 0)
        np.testing.assert_array_equal(regions[1][0], self.second != 0)

    def test_flattened_masks_are_rejected(self):
        self.gt.rename(self.gt.with_name("old"))
        Image.fromarray(self.first).save(self.gt.with_suffix(".png"))
        with self.assertRaisesRegex(FileNotFoundError, "original per-defect"):
            LogicalLocoTest(self.root, "pushpins")


if __name__ == "__main__":
    unittest.main()
