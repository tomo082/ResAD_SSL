"""Exact area under the MVTec LOCO saturated per-region overlap curve."""

import numpy as np
from PIL import Image


# Integration limits distributed with the MVTec LOCO evaluation code.
FPR_LIMITS = (0.01, 0.05, 0.10, 0.30, 1.0)


def _native_map(score, size):
    if score.ndim != 2 or not np.isfinite(score).all():
        raise ValueError("Expected a finite 2D anomaly map")
    image = Image.fromarray(np.asarray(score, dtype=np.float32))
    return np.asarray(image.resize(size, Image.BILINEAR))


def logical_auc_spro(dataset, score_maps):
    """Return normalized partial areas, pooling background pixels across images.

    A region of saturation area k contributes 1/k for each of its k highest
    scores detected. Therefore sPRO can only change at those scores. Count
    background ranks at those breakpoints in a second pass to avoid retaining
    an entire category of native-resolution anomaly maps in RAM.
    """
    if len(score_maps) != len(dataset):
        raise ValueError("Expected one score map per test image")

    scores, increments = [], []
    for index, score in enumerate(score_maps):
        if not dataset.channel_paths[index]:
            continue
        native = _native_map(score, dataset.sizes[index])
        for region, k in dataset.regions(index):
            values = native[region]
            values.partition(len(values) - k)
            levels, counts = np.unique(values[-k:], return_counts=True)
            scores.append(levels)
            increments.append(counts / k)
    if not scores:
        raise ValueError("No logical defect regions to evaluate")

    levels, groups = np.unique(np.concatenate(scores), return_inverse=True)
    gains = np.bincount(groups, weights=np.concatenate(increments)) / len(scores)
    greater = np.zeros(levels.size, dtype=np.int64)
    equal_or_greater = np.zeros_like(greater)
    background_count = 0
    for index, score in enumerate(score_maps):
        native = _native_map(score, dataset.sizes[index])
        background = np.ones(native.shape, dtype=bool)
        for region, _ in dataset.regions(index):
            background[region] = False
        values = np.sort(native[background])
        greater += values.size - np.searchsorted(values, levels, side="right")
        equal_or_greater += values.size - np.searchsorted(values, levels, side="left")
        background_count += values.size
    if not background_count:
        raise ValueError("sPRO requires at least one ground-truth negative pixel")

    # Each pair brackets one tied score. Between pairs only FPR changes.
    fp_pairs = np.column_stack((greater[::-1], equal_or_greater[::-1])) / background_count
    cumulative = np.r_[0., np.cumsum(gains[::-1])]
    overlap_pairs = np.column_stack((cumulative[:-1], cumulative[1:]))
    fpr = np.r_[0., fp_pairs.ravel(), 1.]
    overlap = np.r_[0., overlap_pairs.ravel(), 1.]
    result = {}
    for limit in FPR_LIMITS:
        end = np.searchsorted(fpr, limit, side="left")
        x = np.r_[fpr[:end], limit]
        y = np.r_[overlap[:end], np.interp(limit, fpr[end-1:end+1], overlap[end-1:end+1])]
        result[f"logical_auc_spro_fpr_{limit:g}"] = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) * 0.5) / limit)
    return result
