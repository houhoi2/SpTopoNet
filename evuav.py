import os
from pathlib import Path

import numpy as np
import spconv.pytorch as spconv
import torch
from torch.utils.data import Dataset

SPATIAL_SHAPE = (352, 288, 32768)


class EvUAV(Dataset):
    def __init__(self, root, split, max_events=700000, limit=None):
        self.directory = Path(root) / split
        self.split = split
        self.max_events = max_events
        self.files = [name for name in os.listdir(self.directory) if name.endswith(".npz")][:limit]
        if not self.files:
            raise ValueError(f"No NPZ clips found in {self.directory}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.directory / self.files[index]
        with np.load(path) as archive:
            locations = archive["ev_loc"]
            events = archive["evs_norm"]
        if self.split == "train" and len(locations) >= self.max_events:
            selected = np.random.choice(len(locations), self.max_events, replace=False)
            locations, events = locations[selected], events[selected]
        return path.stem, locations, events


def mean_voxelize(locations, features):

    locations = np.ascontiguousarray(locations, dtype=np.int64)
    features = np.ascontiguousarray(features, dtype=np.float32)
    if locations.ndim != 2 or locations.shape[1] != 3 or not len(locations):
        raise ValueError("Expected a nonempty array of x, y, and t coordinates.")
    if features.shape != (len(locations), 4):
        raise ValueError("Expected four feature columns per event.")
    if (locations < 0).any() or (locations >= SPATIAL_SHAPE).any():
        raise ValueError(f"Event coordinates must be within {SPATIAL_SHAPE}.")
    _, height, depth = SPATIAL_SHAPE
    x, y, t = locations.T
    keys = (x * height + y) * depth + t
    _, first, inverse, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    order = first.argsort()
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order), dtype=order.dtype)
    point_to_voxel = mapping[inverse]


    reciprocal = np.float32(1.0) / counts.astype(np.float32)
    voxel_features = np.zeros((len(order), 4), dtype=np.float32)
    np.add.at(voxel_features, point_to_voxel, features * reciprocal[inverse, None])
    return locations[first[order]], voxel_features, point_to_voxel


def collate_single_clip(batch):
    if len(batch) != 1:
        raise ValueError("SpTopoNet processes one EV-UAV clip at a time.")
    name, locations, events = batch[0]
    voxels, features, mapping = mean_voxelize(locations, events[:, :4])
    locations = np.pad(np.ascontiguousarray(locations, dtype=np.int64), ((0, 0), (1, 0)))
    voxel_indices = np.pad(voxels.astype(np.int32), ((0, 0), (1, 0)))
    sparse = spconv.SparseConvTensor(
        torch.from_numpy(features).cuda(), torch.from_numpy(voxel_indices).cuda(),
        SPATIAL_SHAPE, batch_size=1,
    )
    return {
        "name": name,
        "voxel_ev": sparse,
        "locs": torch.from_numpy(locations),
        "p2v_map": torch.from_numpy(mapping),
        "seg_label": torch.from_numpy(events[:, 4].copy()),
        "idx_label": events[:, 5],
    }
