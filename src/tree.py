import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils import check_random_state
from sklearn.exceptions import NotFittedError

from src._tree import (
    find_best_spatial_split_cython,
    find_best_time_split_cython,
    partition_indices_cython,
    apply_temporal_filter_cython
)


class Node:
    __slots__ = ['depth', 'feature_index', 'threshold', 'left', 'right', 'value', 'leaf_id', 'valid_time_intervals',
                 '_model']

    def __init__(self, depth):
        self.depth = depth
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.leaf_id = None
        self.valid_time_intervals = None
        self._model = None

#  Note: This is the implementation for TNT
#  we called it very fast stable decision tree initially
#  and somewhat jokingly because of the ExtremelyFastDecisionTree (EFDT)
#  Like EFDT, the original version of TNT was not very fast.
class VeryFastStableDecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, min_samples_split=20, min_ig=0.01, time_penalty=0.005,
                 mwu_alpha=0.05, max_thresholds=10, leaf_model: ClassifierMixin = None,
                 random_state=None):
        self.min_samples_split = min_samples_split
        self.min_ig = min_ig
        self.time_penalty = time_penalty
        self.mwu_alpha = mwu_alpha
        self.max_thresholds = max_thresholds
        self.leaf_model = leaf_model
        self.random_state = random_state
        self.root = None
        self.n_leaves = 0
        self._classes = None

    def fit(self, X, y, time_indices=None):
        self.rng_ = check_random_state(self.random_state)
        self.X_ = np.ascontiguousarray(X, dtype=np.float64)

        self._classes, y_encoded = np.unique(y, return_inverse=True)
        self.y_ = np.ascontiguousarray(y_encoded, dtype=np.int64)

        time_indices = np.arange(len(y)) if time_indices is None else np.asarray(time_indices)
        self.time_indices_ = np.ascontiguousarray(time_indices, dtype=np.float64)

        # Fixed-Size Binning
        self.n_features = self.X_.shape[1]
        self.n_classes = len(self._classes)

        # Pre-allocate arrays
        thresholds_matrix = np.full((self.n_features, self.max_thresholds), np.inf, dtype=np.float64)
        self.n_thresholds_ = np.zeros(self.n_features, dtype=np.int32)

        for feat_idx in range(self.n_features):
            col = self.X_[:, feat_idx]
            sample_size = min(len(col), 10000)
            sample_col = self.rng_.choice(col, sample_size, replace=False) if sample_size < len(col) else col

            unique_vals = np.unique(sample_col)
            if len(unique_vals) > self.max_thresholds:
                feat_thresh = np.quantile(sample_col, np.linspace(0.05, 0.95, self.max_thresholds))
            else:
                feat_thresh = unique_vals

            self.n_thresholds_[feat_idx] = len(feat_thresh)
            thresholds_matrix[feat_idx, :len(feat_thresh)] = feat_thresh

        # Flatten for Cython memoryview
        self.flat_thresholds_ = thresholds_matrix.flatten()

        # Index-Based Tree Building ---
        self.n_leaves = 0
        initial_indices = np.arange(len(self.X_), dtype=np.int32)
        self.root = self._build_tree(initial_indices, depth=0)

        return self

    def apply(self, X, time_indices=None):
        return self._batch_predict(X, time_indices, return_type='leaf')

    def predict(self, X, time_indices=None):
        if self.root is None:
            raise NotFittedError("This model has not been fitted yet.")

        pred_indices = self._batch_predict(X, time_indices, return_type='value')

        is_numeric = np.issubdtype(self._classes.dtype, np.number)
        result_dtype = float if is_numeric else object

        result = np.full(len(pred_indices), np.nan, dtype=result_dtype)
        valid_mask = ~np.isnan(pred_indices)

        if valid_mask.any():
            result[valid_mask] = self._classes[pred_indices[valid_mask].astype(int)]

        return result

    def _batch_predict(self, X, time_indices, return_type='value'):
        X = np.asarray(X, dtype=np.float64)
        time_indices = np.full(len(X), np.inf) if time_indices is None else np.asarray(time_indices)

        results = np.full(len(X), np.nan, dtype=float)
        indices = np.arange(len(X))

        self._vectorized_traverse(X, time_indices, indices, self.root, results, return_type)
        return results

    def _vectorized_traverse(self, X, time_indices, indices, node, results, return_type):
        if len(indices) == 0: return

        valid_mask = np.ones(len(indices), dtype=bool)
        if node.valid_time_intervals is not None:
            valid_mask = np.zeros(len(indices), dtype=bool)
            for start, end in node.valid_time_intervals:
                valid_mask |= (time_indices[indices] >= start) & (time_indices[indices] <= end)

        valid_indices = indices[valid_mask]
        if len(valid_indices) == 0: return

        if node.leaf_id is not None:
            if return_type == 'leaf':
                results[valid_indices] = node.leaf_id
            elif node._model is not None:
                results[valid_indices] = node._model.predict(X[valid_indices])
            else:
                results[valid_indices] = node.value
            return

        feat_vals = X[valid_indices, node.feature_index]
        left_mask = feat_vals <= node.threshold

        self._vectorized_traverse(X, time_indices, valid_indices[left_mask], node.left, results, return_type)
        self._vectorized_traverse(X, time_indices, valid_indices[~left_mask], node.right, results, return_type)

    def _build_tree(self, indices, depth):
        node = Node(depth)
        y_node = self.y_[indices]
        n_samples = len(indices)

        if n_samples < self.min_samples_split or y_node.min() == y_node.max():
            return self._make_leaf(node, indices)

        time_gain, _ = self._best_time_split(indices)

        best_spatial_gain, best_spatial_feat, best_spatial_thresh = self._best_spatial_split(indices)

        if time_gain > (best_spatial_gain + self.time_penalty) and time_gain > self.min_ig:
            indices, valid_intervals = apply_temporal_filter_cython(
                self.time_indices_,
                self.y_,
                np.ascontiguousarray(indices, dtype=np.int32),
                self.min_samples_split,
                self.min_ig,
                self.mwu_alpha,
                self.max_thresholds,
                self.n_classes
            )
            node.valid_time_intervals = valid_intervals
            y_node = self.y_[indices]

            if len(indices) < self.min_samples_split or len(y_node) == 0 or y_node.min() == y_node.max():
                return self._make_leaf(node, indices)

            best_spatial_gain, best_spatial_feat, best_spatial_thresh = self._best_spatial_split(indices)

        if best_spatial_feat == -1:
            return self._make_leaf(node, indices)

        node.feature_index = best_spatial_feat
        node.threshold = best_spatial_thresh

        split_idx = partition_indices_cython(self.X_, indices, best_spatial_feat, best_spatial_thresh)
        node.left = self._build_tree(indices[:split_idx], depth + 1)
        node.right = self._build_tree(indices[split_idx:], depth + 1)

        return node

    def _make_leaf(self, node, indices):
        y_node = self.y_[indices]
        if len(y_node) == 0:
            node.value = np.nan
        else:
            node.value = float(np.bincount(y_node).argmax())

        self.n_leaves += 1
        node.leaf_id = float(self.n_leaves)

        if self.leaf_model is not None and len(y_node) > 0 and y_node.min() != y_node.max():
            node._model = clone(self.leaf_model)
            node._model.fit(self.X_[indices], y_node)

        return node

    def _best_time_split(self, indices):
        t_sub = self.time_indices_[indices]
        min_val, max_val = np.min(t_sub), np.max(t_sub)
        if min_val == max_val: return -1.0, 0.0

        sample_size = min(len(t_sub), 2000)
        sample_t = self.rng_.choice(t_sub, sample_size, replace=False) if sample_size < len(t_sub) else t_sub

        unique_vals = np.unique(sample_t)
        if len(unique_vals) > self.max_thresholds:
            t_thresh = np.quantile(sample_t, np.linspace(0.05, 0.95, self.max_thresholds))
            num_thresh = self.max_thresholds
        else:
            t_thresh = unique_vals
            num_thresh = len(unique_vals)

        padded_thresh = np.full(self.max_thresholds, np.inf, dtype=np.float64)
        padded_thresh[:num_thresh] = t_thresh

        return find_best_time_split_cython(
            self.time_indices_,
            self.y_,
            np.ascontiguousarray(indices, dtype=np.int32),
            padded_thresh,
            num_thresh,
            self.n_classes
        )

    def _best_spatial_split(self, indices):
        return find_best_spatial_split_cython(
            self.X_,
            self.y_,
            np.ascontiguousarray(indices, dtype=np.int32),
            self.flat_thresholds_,
            self.n_thresholds_,
            self.n_features,
            self.max_thresholds,
            self.n_classes
        )