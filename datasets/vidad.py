"""VID-AD tasks use image labels and a separate normal reference pool per condition."""

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


DEFAULT_REFERENCE_JSON = Path(__file__).resolve().parents[1] / "data/vidad_manual_references.json"
CATEGORIES = ("Balls", "Blocks", "Cookies", "Dishes", "Fruits", "Ropes", "Stationery", "Sticks", "Tapes", "Tools")
CONDITIONS = ("", "Blurry_CD", "Cable_BG", "Low-light_CD", "Mesh_BG")
TASK_DIRS = {
    f"{category.lower()}__{condition.lower().replace('-', '_') or 'base'}":
        category + (f"_{condition}" if condition else "")
    for category in CATEGORIES for condition in CONDITIONS
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_reference_tasks(path=DEFAULT_REFERENCE_JSON, class_name=None):
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    tasks = manifest.get("by_task") if isinstance(manifest, dict) else None
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError(f"{path} must contain a non-empty by_task mapping.")
    if class_name:
        if class_name not in tasks:
            raise ValueError(f"Missing reference task {class_name!r} in {path}.")
        tasks = {class_name: tasks[class_name]}
    for task, names in tasks.items():
        if task not in TASK_DIRS:
            raise ValueError(f"Unknown VID-AD task {task!r} in {path}.")
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str) or Path(name).name != name
            or Path(name).suffix.lower() not in IMAGE_EXTENSIONS for name in names
        ):
            raise ValueError(f"{path}: {task} requires a list of image filenames.")
        if len(set(names)) != len(names) or len(names) != manifest.get("num_ref_shot", len(names)):
            raise ValueError(f"{path}: duplicate references or incorrect shot count for {task}.")
    return tasks


def reference_paths(root, task, filenames):
    directory = Path(root) / TASK_DIRS[task] / "train" / "good"
    paths = [directory / name for name in filenames]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing VID-AD reference for {task}: {path}")
    return paths


class VIDAD(Dataset):
    CLASS_NAMES = tuple(TASK_DIRS)

    def __init__(self, root, class_name, img_size=224, normalize="w50"):
        test_dir = Path(root) / TASK_DIRS[class_name] / "test"
        self.image_paths = []
        self.labels = []
        for label, subset in enumerate(("good", "logical_anomalies")):
            directory = test_dir / subset
            paths = sorted(p for p in directory.rglob("*")
                           if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if not paths:
                raise ValueError(f"No VID-AD test images for {class_name} in {directory}.")
            self.image_paths.extend(paths)
            self.labels.extend([label] * len(paths))

        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        if normalize == "imagebind":
            mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        self.transform = T.Compose([
            T.Resize(img_size, T.InterpolationMode.BICUBIC), T.CenterCrop(img_size),
            T.ToTensor(), T.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        with Image.open(self.image_paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]
