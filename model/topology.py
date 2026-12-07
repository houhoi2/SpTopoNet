import math

import torch
from torch import nn


class SpatialConsistencyModule(nn.Module):


    def __init__(self, channels, scale):
        super().__init__()
        self.scale = scale
        self.local_weight = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, features):
        if not len(features):
            return features
        return features + self.scale * self.local_weight(features) * features.mean(0)


class GraphAttention(nn.Module):


    def __init__(self, channels, neighbors=6, heads=4):
        super().__init__()
        self.neighbors = neighbors
        self.heads = heads
        self.head_dim = channels // heads
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.edge_bias = nn.Sequential(
            nn.Linear(1, heads),
            nn.ReLU(),
            nn.Linear(heads, heads),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, features, coordinates):
        count = len(features)
        if count <= 1:
            return self.norm(features)
        distances = torch.cdist(
            coordinates, coordinates, compute_mode="donot_use_mm_for_euclid_dist"
        )
        distances.fill_diagonal_(float("inf"))
        edge_distances, neighbors = distances.topk(
            min(self.neighbors, count - 1), largest=False
        )
        queries, keys, values = self.qkv(features).reshape(
            count, 3, self.heads, self.head_dim
        ).unbind(dim=1)
        logits = (queries[:, None] * keys[neighbors]).sum(dim=-1) / math.sqrt(self.head_dim)
        inverse_distance = edge_distances.clamp_min(1e-8).reciprocal()
        logits = logits + self.edge_bias(inverse_distance[..., None].to(features.dtype))
        attended = (logits.softmax(dim=1)[..., None] * values[neighbors]).sum(dim=1)
        return self.norm(features + attended.reshape_as(features))


def _linear_cells(cells, size):
    return (cells[..., 0] * size + cells[..., 1]) * size + cells[..., 2]


def _grid_samples(coordinates, limit):

    size = int(limit ** (1 / 3))
    lower = coordinates.amin(dim=0)
    extent = (coordinates.amax(dim=0) - lower).clamp_min(1e-6)
    grid = (coordinates - lower) * (size / extent)
    cells = grid.floor().long().clamp(0, size - 1)
    cell_ids = _linear_cells(cells, size)
    center_distance = (grid - (cells + 0.5)).square().sum(dim=1)
    by_distance = center_distance.argsort()
    rank = torch.arange(len(cell_ids), device=cell_ids.device)
    ordered = by_distance[(cell_ids[by_distance] * len(rank) + rank).argsort()]
    ordered_cells = cell_ids[ordered]
    first = torch.ones_like(ordered_cells, dtype=torch.bool)
    first[1:] = ordered_cells[1:] != ordered_cells[:-1]
    selected = ordered[first]
    lookup = cell_ids.new_full((size**3,), -1)
    lookup[cell_ids[selected]] = torch.arange(len(selected), device=selected.device)
    return selected, grid, lookup, size


def _restore_grid_features(features, coordinates, sampled_coordinates, grid, lookup, size):

    centered = (grid - 0.5).clamp(0, size - 1)
    restored = []
    for positions, query in zip(centered.split(2048), coordinates.split(2048)):
        xy = positions[:, :2]
        lower = xy.floor()
        fraction = xy - lower
        offsets = lookup.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
        corners = (lower.long()[:, None] + offsets).clamp_max(size - 1)
        time = positions[:, 2].round().long()[:, None, None].expand(-1, 4, -1)
        cells = torch.cat([corners, time], dim=-1)
        indices = lookup[_linear_cells(cells, size)]
        weights = torch.where(
            offsets.bool(), fraction[:, None], 1 - fraction[:, None]
        ).prod(dim=-1)
        weights = weights * (indices >= 0)
        weight_sum = weights.sum(dim=1, keepdim=True)
        normalized = weights / torch.where(
            weight_sum > 0, weight_sum, torch.ones_like(weight_sum)
        )
        blended = (features[indices.clamp_min(0)] * normalized.to(features.dtype)[..., None]).sum(1)
        missing = weight_sum[:, 0] == 0
        if missing.any():
            nearest = torch.cdist(
                query[missing], sampled_coordinates,
                compute_mode="donot_use_mm_for_euclid_dist",
            ).argmin(dim=1)
            blended[missing] = features[nearest]
        restored.append(blended)
    return torch.cat(restored)


class TopologicalLearningModule(nn.Module):


    def __init__(self, channels, samples, scale):
        super().__init__()
        self.samples = samples
        self.attention = GraphAttention(channels)
        self.consistency = SpatialConsistencyModule(channels, scale)
        self.fusion = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.LayerNorm(channels),
            nn.ReLU(),
        )

    def forward(self, features, coordinates):
        if not len(features):
            return features
        if len(features) > self.samples:
            selected, grid, lookup, size = _grid_samples(coordinates, self.samples)
            sampled_coordinates = coordinates[selected]
            enhanced = self.consistency(self.attention(features[selected], sampled_coordinates))
            enhanced = _restore_grid_features(
                enhanced, coordinates, sampled_coordinates, grid, lookup, size
            )
        else:
            enhanced = self.consistency(self.attention(features, coordinates))
        return features + self.fusion(torch.cat([features, enhanced], dim=-1))


def apply_by_cloud(sparse, transform, use_coordinates=False):
    features = sparse.features
    if not len(features):
        return sparse
    batch_ids = sparse.indices[:, 0]
    updated = torch.empty_like(features)
    for batch_id in batch_ids.unique():
        mask = batch_ids == batch_id
        if use_coordinates:
            coordinates = sparse.indices[mask, 1:].float()
            updated[mask] = transform(features[mask], coordinates)
        else:
            updated[mask] = transform(features[mask])
    return sparse.replace_feature(updated)
