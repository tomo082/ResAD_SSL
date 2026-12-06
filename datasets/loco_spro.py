"""Original per-defect annotations for MVTec LOCO logical localization."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


class LogicalLocoTest(Dataset):
    def __init__(self, root, class_name):
        class_root = Path(root) / class_name
        config_path = class_root / "defects_config.json"
        with config_path.open(encoding="utf-8") as file:
            configs = json.load(file)
        self.defects = {entry["pixel_value"]: entry for entry in configs}
        logical_gt = class_root / "ground_truth_original" / "logical_anomalies"
        if not logical_gt.is_dir():
            logical_gt = class_root / "ground_truth" / "logical_anomalies"
        self.image_paths = []
        self.anomaly_types = []
        self.channel_paths = []
        self.sizes = []
        for subset in ("good", "logical_anomalies"):
            folder = class_root / "test" / subset
            paths = sorted(folder.glob("*.png"))
            if not paths:
                raise ValueError(f"No LOCO test images in {folder}")
            for path in paths:
                channels = ()
                if subset == "logical_anomalies":
                    gt = logical_gt / path.stem
                    channels = tuple(sorted(gt.glob("*.png")))
                    if not channels:
                        raise FileNotFoundError(f"Expected original per-defect PNGs in {gt}")
                with Image.open(path) as image:
                    self.sizes.append(image.size)
                self.image_paths.append(path)
                self.anomaly_types.append(subset)
                self.channel_paths.append(channels)
        # Keep the whole field of view so scores can be mapped to native GT pixels.
        self.transform = T.Compose([
            T.Resize((224, 224), T.InterpolationMode.BICUBIC), T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        with Image.open(self.image_paths[index]) as image:
            return self.transform(image.convert("RGB")), int(bool(self.channel_paths[index]))

    def regions(self, index):
        for path in self.channel_paths[index]:
            with Image.open(path) as image:
                channel = np.asarray(image)
            if channel.ndim != 2 or channel.shape[::-1] != self.sizes[index] or channel.dtype.kind not in "ui":
                raise ValueError(f"Expected a native-size, single-channel integer mask at {path}")
            defect_id = int(channel.max())
            region = channel != 0
            if not defect_id or np.any(region & (channel != defect_id)) or defect_id not in self.defects:
                raise ValueError(f"Expected a single configured nonzero defect ID at {path}, maximum {defect_id}")
            config = self.defects[defect_id]
            threshold = config["saturation_threshold"]
            area = int(region.sum())
            saturation = int(threshold * area) if config["relative_saturation"] else min(threshold, area)
            if not 1 <= saturation <= area or int(saturation) != saturation:
                raise ValueError(f"Invalid saturation area {saturation} for {path} ({area} pixels)")
            yield region, int(saturation)
