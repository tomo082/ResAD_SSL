import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from datasets.vidad import VIDAD, read_reference_tasks, reference_paths
from eval_ib_heatmap import MAP_KEYS, average_metrics, metrics_to_dict, save_class_heatmaps, save_metric_files
from utils import calculate_metrics


class VIDADTest(unittest.TestCase):
    def test_reference_order_and_condition(self):
        tasks = read_reference_tasks()
        self.assertEqual(set(tasks), set(VIDAD.CLASS_NAMES))
        self.assertEqual(len(tasks), 50)
        task = "balls__low_light_cd"
        with tempfile.TemporaryDirectory() as root:
            pool = Path(root) / "Balls_Low-light_CD/train/good"
            pool.mkdir(parents=True)
            names = list(reversed(tasks[task]))
            for name in names:
                (pool / name).touch()
            (pool / "unselected.jpg").touch()
            self.assertEqual(reference_paths(root, task, names), [pool / n for n in names])
            (pool / names[0]).unlink()
            with self.assertRaisesRegex(FileNotFoundError, names[0]):
                reference_paths(root, task, names)

    def test_test_split_and_nested_image_labels(self):
        with tempfile.TemporaryDirectory() as root:
            for folder in ("train/good", "test/good", "test/logical_anomalies/Placement"):
                path = Path(root) / "Balls" / folder
                path.mkdir(parents=True)
                Image.new("RGB", (8, 8)).save(path / "000.jpg")
                (path / "notes.txt").touch()
            data = VIDAD(root, "balls__base", img_size=8)
            self.assertEqual(len(data), 2)
            self.assertEqual(data.labels, [0, 1])
            image, label = data[1]
            self.assertEqual(tuple(image.shape), (3, 8, 8))
            self.assertEqual(label, 1)

    def test_image_only_and_masked_metrics(self):
        scores = np.arange(200, dtype=np.float32).reshape(2, 10, 10)
        labels = np.array([0, 1])
        masks = scores > 149
        with patch("utils.calculate_aupro", return_value=0.5) as aupro:
            image = calculate_metrics(scores, labels, None)
            self.assertEqual(image, (1.0, 1.0, 1.0))
            aupro.assert_not_called()
            masked = calculate_metrics(scores, labels, masks)
            self.assertEqual(masked[:3], image)
            self.assertEqual(masked[3:], (1.0, 1.0, 1.0, 0.5))

    def test_imagebind_export_without_masks(self):
        image = (1.0, 0.8, 0.7)
        scores_by_type = {key: metrics_to_dict(image) for key in ("Logps", "BScore", "Merged")}
        average = average_metrics({"balls__base": scores_by_type})
        self.assertEqual(set(average["Merged"]), {"image_auc", "image_ap", "image_f1"})
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(output_dir=root, max_images=1, overwrite=False, checkpoint="test.pth")
            metrics = {
                "test_imgs": np.zeros((1, 3, 10, 10)), "labels": [1], "gt_masks": None,
                **{key: np.zeros((1, 10, 10)) for key in MAP_KEYS.values()},
            }
            saved = save_class_heatmaps(args, "vidad", "balls__base", SimpleNamespace(image_paths=["000.jpg"]), metrics)
            self.assertEqual(saved, (1, 0))
            save_metric_files(args, "vidad", {"balls__base": scores_by_type}, average)
            with (Path(root) / "vidad/metrics.csv").open() as handle:
                self.assertEqual(next(csv.reader(handle)), ["class_name", "score_type", *average["Merged"]])
            with (Path(root) / "vidad/metrics.json").open() as handle:
                self.assertEqual(json.load(handle)["average"], average)


if __name__ == "__main__":
    unittest.main()
