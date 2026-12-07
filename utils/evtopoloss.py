import torch
import torch.nn as nn
import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from torch.autograd import Function
import time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from collections import OrderedDict
import threading


class PersistenceCache:


    def __init__(self, max_cache_size=300):
        self.cache = OrderedDict()
        self.max_cache_size = max_cache_size
        self.cache_lock = threading.Lock()

    def _generate_key(self, points):

        try:
            if len(points) == 0:
                return "empty"


            centroid = np.mean(points, axis=0)
            centered_points = points - centroid

            if len(points) > 3:
                cov_matrix = np.cov(centered_points.T)
                eigenvals = np.sort(np.linalg.eigvals(cov_matrix))[::-1]
                key_features = np.concatenate([
                    centroid,
                    eigenvals,
                    [len(points)],
                    [np.std(points)]
                ])
            else:
                key_features = np.concatenate([
                    centroid,
                    [len(points)],
                    points.flatten()[:6]
                ])

            key_str = np.array2string(key_features, precision=3, suppress_small=True)
            return hash(key_str)

        except Exception:
            return hash(points.tobytes())

    def get(self, points):

        key = self._generate_key(points)

        with self.cache_lock:
            if key in self.cache:
                result = self.cache.pop(key)
                self.cache[key] = result
                return result
            return None

    def put(self, points, persistence_result):

        key = self._generate_key(points)

        with self.cache_lock:
            if len(self.cache) >= self.max_cache_size:
                self.cache.popitem(last=False)
            self.cache[key] = persistence_result

    def clear(self):

        with self.cache_lock:
            self.cache.clear()


persistence_cache = PersistenceCache(max_cache_size=400)


class _TopologySurrogate(Function):


    @staticmethod
    def forward(ctx, pred_points, true_points, pred_probs, true_probs, max_dim=1, alpha=1.0):

        start_time = time.time()
        device = pred_points.device


        pred_threshold, true_threshold = compute_adaptive_thresholds(pred_probs, true_probs)

        pred_mask = pred_probs > pred_threshold
        true_mask = true_probs > true_threshold


        ctx.save_for_backward(
            pred_points, true_points, pred_probs, true_probs,
            pred_mask, true_mask,
            torch.tensor([pred_threshold], device=device),
            torch.tensor([true_threshold], device=device)
        )
        ctx.max_dim = max_dim
        ctx.alpha = alpha
        ctx.device = device


        topo_loss = compute_topological_loss_optimized(
            pred_points, true_points, pred_probs, true_probs,
            max_dim, pred_threshold, true_threshold
        )

        forward_time = time.time() - start_time

        return alpha * topo_loss

    @staticmethod
    def backward(ctx, grad_output):

        start_time = time.time()

        (pred_points, true_points, pred_probs, true_probs,
         pred_mask, true_mask, pred_th, true_th) = ctx.saved_tensors
        device = ctx.device


        grad_pred_probs = torch.zeros_like(pred_probs, device=device)


        threshold_margin = 0.25
        active_mask = (pred_probs > (pred_th - threshold_margin)) & \
                     (pred_probs < (pred_th + threshold_margin))
        active_indices = torch.where(active_mask)[0]

        if len(active_indices) == 0:
            gradients = (None, None, grad_pred_probs, None, None, None)
            return gradients[:len(ctx.needs_input_grad)]

        try:

            grad_pred_probs = compute_topology_gradient(
                pred_points, true_points, pred_probs, true_probs,
                pred_mask, true_mask, active_indices
            )
        except Exception as e:

            grad_pred_probs[active_indices] = 0.001

        backward_time = time.time() - start_time

        gradients = (None, None, ctx.alpha * grad_output * grad_pred_probs, None, None, None)
        return gradients[:len(ctx.needs_input_grad)]


def compute_adaptive_thresholds(pred_probs, true_probs, strategy='balanced'):

    device = pred_probs.device


    true_threshold = 0.5
    true_count = torch.sum(true_probs > true_threshold).item()

    if true_count == 0:
        return 0.6, true_threshold

    if strategy == 'adaptive':
        target_ratio = (true_count / len(pred_probs)) * np.random.uniform(0.9, 1.1)
        target_ratio = max(0.01, min(0.95, target_ratio))
        pred_threshold = torch.quantile(pred_probs, 1 - target_ratio).item()

    elif strategy == 'quantile':
        if true_count > 0 and len(pred_probs) > 0:
            target_ratio = true_count / len(pred_probs)
            target_ratio = min(max(target_ratio, 0.01), 0.99)
            pred_threshold = torch.quantile(pred_probs, 1 - target_ratio).item()
        else:
            pred_threshold = 0.6

    else:
        fixed_threshold = 0.5
        if true_count > 0 and len(pred_probs) > 0:
            target_ratio = true_count / len(pred_probs)
            adaptive_threshold = torch.quantile(pred_probs, 1 - target_ratio).item()
            pred_threshold = 0.6 * fixed_threshold + 0.4 * adaptive_threshold
        else:
            pred_threshold = fixed_threshold


    pred_threshold = max(0.05, min(0.95, pred_threshold))

    return pred_threshold, true_threshold


def compute_topology_gradient(pred_points, true_points, pred_probs, true_probs,
                             pred_mask, true_mask, active_indices):

    device = pred_points.device
    grad_pred_probs = torch.zeros_like(pred_probs)


    pred_filtered = pred_points[pred_mask]
    true_filtered = true_points[true_mask]

    if len(pred_filtered) == 0 or len(true_filtered) == 0:
        return grad_pred_probs


    batch_size = 8000

    for start_idx in range(0, len(active_indices), batch_size):
        end_idx = min(start_idx + batch_size, len(active_indices))
        batch_indices = active_indices[start_idx:end_idx]

        if len(batch_indices) == 0:
            continue

        try:
            active_points = pred_points[batch_indices]


            if len(pred_filtered) > 0:
                dists_pred = torch.cdist(active_points, pred_filtered)
                min_dists_pred, _ = torch.min(dists_pred, dim=1)

                dists_true = torch.cdist(active_points, true_filtered)
                min_dists_true, _ = torch.min(dists_true, dim=1)

                distance_diff = min_dists_pred - min_dists_true
                gradients = torch.tanh(distance_diff * 2.0) * 0.1

                grad_pred_probs[batch_indices] = gradients

        except Exception:
            grad_pred_probs[batch_indices] = 0.001


    grad_norm = torch.norm(grad_pred_probs[active_indices])
    if grad_norm > 0:
        grad_pred_probs[active_indices] /= grad_norm
        grad_pred_probs[active_indices] *= 0.01

    return grad_pred_probs


def compute_topological_loss_optimized(pred_points, true_points, pred_probs, true_probs,
                                     max_dim=1, pred_threshold=0.5, true_threshold=0.5):

    device = pred_points.device

    try:

        pred_mask = pred_probs > pred_threshold
        true_mask = true_probs > true_threshold

        pred_count = torch.sum(pred_mask).item()
        true_count = torch.sum(true_mask).item()

        if pred_count < 3 or true_count < 3:
            return torch.tensor(0.0, device=device, dtype=pred_points.dtype)


        pred_filtered = pred_points[pred_mask]
        true_filtered = true_points[true_mask]


        max_points = 1000
        pred_sampled = smart_sampling(pred_filtered, max_points)
        true_sampled = smart_sampling(true_filtered, max_points)


        pred_np = pred_sampled.detach().cpu().numpy()
        true_np = true_sampled.detach().cpu().numpy()


        pred_persistence = compute_persistence_cached(pred_np, max_dim)
        true_persistence = compute_persistence_cached(true_np, max_dim)


        h0_loss = compute_betti_loss_optimized(pred_persistence, true_persistence, dim=0)
        h1_loss = (
            compute_betti_loss_optimized(pred_persistence, true_persistence, dim=1)
            if max_dim >= 1 else 0
        )

        return torch.tensor(h0_loss + h1_loss, device=device, dtype=pred_points.dtype)

    except Exception as e:
        return torch.tensor(0.0, device=device, dtype=pred_points.dtype)


def smart_sampling(points, max_points, strategy='fps'):

    if points.shape[0] <= max_points:
        return points

    if strategy == 'fps':
        return farthest_point_sampling_optimized(points, max_points)
    elif strategy == 'random':
        indices = torch.randperm(points.shape[0])[:max_points]
        return points[indices]
    else:
        return farthest_point_sampling_optimized(points, max_points)


def farthest_point_sampling_optimized(points, n_samples):

    N = points.shape[0]
    device = points.device

    if N <= n_samples:
        return points

    sampled_indices = torch.zeros(n_samples, dtype=torch.long, device=device)
    distances = torch.full((N,), float('inf'), device=device)


    farthest = torch.randint(0, N, (1,), device=device)
    sampled_indices[0] = farthest

    for i in range(1, n_samples):

        last_point = points[farthest]
        dist = torch.sum((points - last_point) ** 2, dim=1)


        mask = dist < distances
        distances[mask] = dist[mask]


        farthest = torch.argmax(distances)
        sampled_indices[i] = farthest

    return points[sampled_indices]


def compute_persistence_cached(points, max_dim=1):


    cached_result = persistence_cache.get(points)
    if cached_result is not None:
        return cached_result


    result = compute_persistence_optimized(points, max_dim)
    persistence_cache.put(points, result)

    return result


def compute_persistence_optimized(points, max_dim=1):

    if len(points) < 3:
        return {'dgms': [np.array([]), np.array([])]}

    try:

        distances = pdist(points, metric='euclidean')


        max_edge_length = np.percentile(distances, 85)


        if len(points) > 500:
            distance_matrix = squareform(distances)
            sparse_matrix = csr_matrix(distance_matrix)


            mst = minimum_spanning_tree(sparse_matrix)
            mst_dense = mst.toarray()


            flat_distances = distance_matrix.flatten()
            additional_threshold = np.percentile(flat_distances, 20)

            enhanced_matrix = mst_dense.copy()
            mask = (distance_matrix <= additional_threshold) & (distance_matrix > 0)
            enhanced_matrix[mask] = distance_matrix[mask]

            result = ripser(
                enhanced_matrix,
                maxdim=max_dim,
                distance_matrix=True,
                thresh=max_edge_length
            )
        else:
            result = ripser(
                squareform(distances),
                maxdim=max_dim,
                distance_matrix=True,
                thresh=max_edge_length
            )

        return result

    except Exception as e:
        return {'dgms': [np.array([]), np.array([])]}


def compute_betti_loss_optimized(pred_persistence, true_persistence, dim=0):

    try:
        pred_dgm = pred_persistence['dgms'][dim] if dim < len(pred_persistence['dgms']) else np.array([])
        true_dgm = true_persistence['dgms'][dim] if dim < len(true_persistence['dgms']) else np.array([])

        persistence_threshold = 0.02


        if len(pred_dgm) == 0:
            pred_dgm = np.array([]).reshape(0, 2)
        if len(true_dgm) == 0:
            true_dgm = np.array([]).reshape(0, 2)


        pred_valid = pred_dgm[np.isfinite(pred_dgm).all(axis=1)] if len(pred_dgm) > 0 else np.array([]).reshape(0, 2)
        true_valid = true_dgm[np.isfinite(true_dgm).all(axis=1)] if len(true_dgm) > 0 else np.array([]).reshape(0, 2)


        if len(pred_valid) > 0:
            pred_persistence_values = pred_valid[:, 1] - pred_valid[:, 0]
            pred_betti = np.sum(pred_persistence_values > persistence_threshold)
        else:
            pred_betti = 0

        if len(true_valid) > 0:
            true_persistence_values = true_valid[:, 1] - true_valid[:, 0]
            true_betti = np.sum(true_persistence_values > persistence_threshold)
        else:
            true_betti = 0


        betti_diff = abs(pred_betti - true_betti)
        if betti_diff <= 1:
            betti_loss = 0.5 * (betti_diff ** 2)
        else:
            betti_loss = betti_diff - 0.5


        wasserstein_loss = 0.0
        if len(pred_valid) > 0 and len(true_valid) > 0:
            try:
                wasserstein_loss = compute_wasserstein_distance_optimized(pred_valid, true_valid)
            except:
                wasserstein_loss = 0.0

        return betti_loss + wasserstein_loss

    except Exception as e:
        return 0.0


def compute_wasserstein_distance_optimized(dgm1, dgm2):

    try:

        pers1 = dgm1[:, 1] - dgm1[:, 0]
        pers2 = dgm2[:, 1] - dgm2[:, 0]


        pers1 = pers1[np.isfinite(pers1) & (pers1 > 0)]
        pers2 = pers2[np.isfinite(pers2) & (pers2 > 0)]

        if len(pers1) == 0 or len(pers2) == 0:
            return 0.0


        pers1_sorted = np.sort(pers1)[::-1]
        pers2_sorted = np.sort(pers2)[::-1]


        max_features = 20
        pers1_sorted = pers1_sorted[:max_features]
        pers2_sorted = pers2_sorted[:max_features]


        max_len = max(len(pers1_sorted), len(pers2_sorted))
        pers1_padded = np.pad(pers1_sorted, (0, max_len - len(pers1_sorted)), mode='constant')
        pers2_padded = np.pad(pers2_sorted, (0, max_len - len(pers2_sorted)), mode='constant')


        weights = np.exp(-np.arange(max_len) * 0.1)
        return np.sqrt(np.mean(weights * (pers1_padded - pers2_padded) ** 2))

    except Exception as e:
        return 0.0


class EvTopoLoss(nn.Module):


    def __init__(self, topo_weight=0.05, max_dim=1, device=None):
        super(EvTopoLoss, self).__init__()

        self.topo_weight = topo_weight
        self.max_dim = max_dim
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.bce_loss = nn.BCELoss(reduction='mean')

    def forward(self, preds, labels, ev_locs, p2v_map):


        start_time = time.time()


        preds = preds.to(self.device)
        labels = labels.to(self.device)
        ev_locs = ev_locs.to(self.device)

        if p2v_map is not None:
            p2v_map = p2v_map.to(self.device)
            preds = preds[p2v_map]


        preds = preds.squeeze()
        labels = labels.squeeze()


        preds = torch.clamp(preds, 1e-7, 1-1e-7)


        bce_loss = self.bce_loss(preds, labels.float())


        topo_loss = torch.tensor(0.0, device=self.device)

        if len(ev_locs) > 0 and len(preds) > 0:
            try:
                topo_loss = _TopologySurrogate.apply(
                    ev_locs, ev_locs, preds, labels,
                    self.max_dim, 1.0
                )
            except Exception as e:
                topo_loss = torch.tensor(0.0, device=self.device)


        total_loss = bce_loss + self.topo_weight * topo_loss

        total_time = time.time() - start_time


        loss_dict = {
            "total_loss": total_loss,
            "bce_loss": bce_loss,
            "topo_loss": topo_loss,
            "bce_time": 0.0,
            "topo_time": 0.0,
            "total_time": total_time
        }

        return total_loss, loss_dict


    def clear_cache(self):

        persistence_cache.clear()
