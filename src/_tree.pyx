# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
import numpy as np
cimport numpy as cnp
from cython.parallel import prange
from libc.math cimport log2
from libc.stdlib cimport malloc, free, calloc, qsort

# Helper for qsort to rank values for Mann-Whitney
cdef struct RankItem:
    double value
    int group  # 0 for recent, 1 for historical

cdef int compare_rank_items(const void * a, const void * b) noexcept nogil:
    cdef double va = (<RankItem *> a).value
    cdef double vb = (<RankItem *> b).value
    if va < vb: return -1
    if va > vb: return 1
    return 0

# Fast Mann-Whitney U p-value approximation
cpdef double fast_mwu_p_value(long[:] y_recent, long[:] y_hist) noexcept nogil:
    cdef int n1 = y_recent.shape[0]
    cdef int n2 = y_hist.shape[0]
    if n1 == 0 or n2 == 0: return 1.0

    cdef int total_n = n1 + n2
    cdef RankItem * items = <RankItem *> malloc(total_n * sizeof(RankItem))

    cdef int i
    for i in range(n1):
        items[i].value = <double> y_recent[i]
        items[i].group = 0
    for i in range(n2):
        items[n1 + i].value = <double> y_hist[i]
        items[n1 + i].group = 1

    qsort(items, total_n, sizeof(RankItem), compare_rank_items)

    cdef double rank_sum1 = 0
    for i in range(total_n):
        if items[i].group == 0:
            rank_sum1 += (i + 1)

    free(items)

    cdef double u1 = rank_sum1 - (n1 * (n1 + 1)) / 2.0
    cdef double mean_u = (n1 * n2) / 2.0
    cdef double std_u = ((n1 * n2 * (n1 + n2 + 1)) / 12.0) ** 0.5

    if std_u == 0: return 1.0
    cdef double z = (u1 - mean_u) / std_u
    return z if z > 0 else -z

cpdef int partition_indices_cython(
        const double[:, :] X,
        int[:] indices,
        int feat_idx,
        double threshold
) noexcept nogil:
    cdef int n = indices.shape[0]
    cdef int left = 0
    cdef int right = n - 1
    cdef int temp

    while left <= right:
        if X[indices[left], feat_idx] <= threshold:
            left += 1
        else:
            temp = indices[left]
            indices[left] = indices[right]
            indices[right] = temp
            right -= 1

    return left

cdef int partition_time_indices_cython(const double[:] t_full, int[:] indices, double threshold) noexcept nogil:
    cdef int n = indices.shape[0]
    cdef int left = 0
    cdef int right = n - 1
    cdef int temp

    while left <= right:
        if t_full[indices[left]] <= threshold:
            left += 1
        else:
            temp = indices[left]
            indices[left] = indices[right]
            indices[right] = temp
            right -= 1

    return left

cdef double _entropy_from_counts(int * counts, int n_samples, int n_classes) noexcept nogil:
    if n_samples == 0:
        return 0.0
    cdef double entropy = 0.0
    cdef double p
    cdef int i
    for i in range(n_classes):
        if counts[i] > 0:
            p = <double> counts[i] / n_samples
            entropy -= p * log2(p + 1e-9)
    return entropy

cdef void evaluate_feature(
        int f,
        const double[:, :] X,
        const long[:] y,
        const int[:] node_indices,
        const double[:] thresholds,
        int n_samples,
        int num_thresholds,
        int max_thresholds_alloc,
        int n_classes,
        double current_entropy,
        double * out_gain,
        double * out_thresh
) noexcept nogil:
    cdef int * left_counts = <int *> calloc(n_classes, sizeof(int))
    cdef int * right_counts = <int *> calloc(n_classes, sizeof(int))

    cdef double best_gain = -1.0
    cdef double best_thresh = 0.0

    cdef int t, i, c
    cdef int n_left, n_right
    cdef int row_idx, label
    cdef double p_left, gain

    for t in range(num_thresholds):
        for c in range(n_classes):
            left_counts[c] = 0
            right_counts[c] = 0
        n_left = 0
        n_right = 0

        for i in range(n_samples):
            row_idx = node_indices[i]
            label = y[row_idx]
            if X[row_idx, f] <= thresholds[f * max_thresholds_alloc + t]:
                left_counts[label] += 1
                n_left += 1
            else:
                right_counts[label] += 1
                n_right += 1

        if n_left == 0 or n_right == 0:
            continue

        p_left = <double> n_left / n_samples
        gain = current_entropy - (
                p_left * _entropy_from_counts(left_counts, n_left, n_classes) +
                (1.0 - p_left) * _entropy_from_counts(right_counts, n_right, n_classes)
        )

        if gain > best_gain:
            best_gain = gain
            best_thresh = thresholds[f * max_thresholds_alloc + t]

    out_gain[0] = best_gain
    out_thresh[0] = best_thresh

    free(left_counts)
    free(right_counts)

cpdef tuple find_best_spatial_split_cython(
        const double[:, :] X,
        const long[:] y,
        const int[:] node_indices,
        const double[:] thresholds,
        const int[:] num_thresholds_per_feat,
        int n_features,
        int max_thresholds,
        int n_classes
):
    cdef int n_samples = node_indices.shape[0]
    if n_samples == 0:
        return -1.0, -1, 0.0

    cdef int * parent_counts = <int *> calloc(n_classes, sizeof(int))
    cdef int i
    for i in range(n_samples):
        parent_counts[y[node_indices[i]]] += 1

    cdef double current_entropy = _entropy_from_counts(parent_counts, n_samples, n_classes)

    cdef double * best_gain_per_feat = <double *> malloc(n_features * sizeof(double))
    cdef double * best_thresh_per_feat = <double *> malloc(n_features * sizeof(double))

    cdef int f
    for f in range(n_features):
        best_gain_per_feat[f] = -1.0
        best_thresh_per_feat[f] = 0.0

    for f in prange(n_features, nogil=True):
        evaluate_feature(
            f, X, y, node_indices, thresholds, n_samples,
            num_thresholds_per_feat[f], max_thresholds, n_classes,
            current_entropy,
            &best_gain_per_feat[f],
            &best_thresh_per_feat[f]
        )

    cdef double best_gain = -1.0
    cdef int best_feat = -1
    cdef double best_thresh = 0.0

    for f in range(n_features):
        if best_gain_per_feat[f] > best_gain:
            best_gain = best_gain_per_feat[f]
            best_feat = f
            best_thresh = best_thresh_per_feat[f]

    free(best_gain_per_feat)
    free(best_thresh_per_feat)
    free(parent_counts)

    return best_gain, best_feat, best_thresh

cpdef tuple find_best_time_split_cython(
        const double[:] t_full,
        const long[:] y_full,
        const int[:] indices,
        const double[:] thresholds,
        int num_thresholds,
        int n_classes
):
    cdef int n_samples = indices.shape[0]
    if n_samples == 0:
        return -1.0, 0.0

    cdef int * parent_counts = <int *> calloc(n_classes, sizeof(int))
    cdef int i, c
    for i in range(n_samples):
        parent_counts[y_full[indices[i]]] += 1

    cdef double current_entropy = _entropy_from_counts(parent_counts, n_samples, n_classes)

    cdef double best_gain = -1.0
    cdef double best_thresh = 0.0

    cdef int n_left, n_right
    cdef double p_left, gain
    cdef int * left_counts = <int *> calloc(n_classes, sizeof(int))
    cdef int * right_counts = <int *> calloc(n_classes, sizeof(int))

    cdef int t
    for t in range(num_thresholds):
        for c in range(n_classes):
            left_counts[c] = 0
            right_counts[c] = 0
        n_left = 0
        n_right = 0

        for i in range(n_samples):
            if t_full[indices[i]] <= thresholds[t]:
                left_counts[y_full[indices[i]]] += 1
                n_left += 1
            else:
                right_counts[y_full[indices[i]]] += 1
                n_right += 1

        if n_left == 0 or n_right == 0:
            continue

        p_left = <double> n_left / n_samples
        gain = current_entropy - (
                p_left * _entropy_from_counts(left_counts, n_left, n_classes) +
                (1.0 - p_left) * _entropy_from_counts(right_counts, n_right, n_classes)
        )

        if gain > best_gain:
            best_gain = gain
            best_thresh = thresholds[t]

    free(left_counts)
    free(right_counts)
    free(parent_counts)

    return best_gain, best_thresh

# Internal recursion helper
cdef void _get_time_leaves_rec(
        const double[:] t_full,
        const long[:] y_full,
        int[:] indices,
        double bound_left,
        double bound_right,
        int min_samples_split,
        double min_ig,
        int max_thresholds,
        int n_classes,
        list result_leaves
):
    cdef int n_samples = indices.shape[0]
    if n_samples == 0:
        return

    cdef int i
    cdef long first_y = y_full[indices[0]]
    cdef bint pure = True
    cdef double max_t = t_full[indices[0]]

    for i in range(1, n_samples):
        if y_full[indices[i]] != first_y:
            pure = False
        if t_full[indices[i]] > max_t:
            max_t = t_full[indices[i]]

    if pure or n_samples < min_samples_split:
        result_leaves.append((np.array(indices), bound_left, bound_right, max_t))
        return

    # Use NumPy for unique/quantile to keep it simple
    cdef double[:] t_sub = np.asarray(t_full)[np.asarray(indices)]
    unique_vals = np.unique(np.asarray(t_sub))

    cdef int num_thresholds
    cdef double[:] padded_thresh = np.full(max_thresholds, np.inf, dtype=np.float64)

    if len(unique_vals) > max_thresholds:
        t_thresh = np.quantile(np.asarray(t_sub), np.linspace(0.05, 0.95, max_thresholds))
        num_thresholds = max_thresholds
        for i in range(max_thresholds):
            padded_thresh[i] = t_thresh[i]
    else:
        num_thresholds = len(unique_vals)
        for i in range(num_thresholds):
            padded_thresh[i] = unique_vals[i]

    gain, thresh = find_best_time_split_cython(
        t_full, y_full, indices, padded_thresh, num_thresholds, n_classes
    )

    if gain < min_ig or thresh == 0.0:
        result_leaves.append((np.array(indices), bound_left, bound_right, max_t))
        return

    cdef int split_idx = partition_time_indices_cython(t_full, indices, thresh)

    _get_time_leaves_rec(t_full, y_full, indices[:split_idx], bound_left, thresh,
                         min_samples_split, min_ig, max_thresholds, n_classes, result_leaves)
    _get_time_leaves_rec(t_full, y_full, indices[split_idx:], thresh, bound_right,
                         min_samples_split, min_ig, max_thresholds, n_classes, result_leaves)

# Helper for sorting leaves by their max timeframe without using a lambda closure
cdef double _get_leaf_time(object leaf):
    return <double> leaf[3]

cpdef tuple apply_temporal_filter_cython(
        const double[:] t_full,
        const long[:] y_full,
        int[:] indices,
        int min_samples_split,
        double min_ig,
        double mwu_alpha,
        int max_thresholds,
        int n_classes
):
    cdef list all_leaves = []
    cdef double min_t = 0.0
    cdef int i
    cdef int n = indices.shape[0]

    if n == 0:
        return np.asarray(indices), []

    min_t = t_full[indices[0]]
    for i in range(1, n):
        if t_full[indices[i]] < min_t:
            min_t = t_full[indices[i]]

    _get_time_leaves_rec(t_full, y_full, indices, min_t, np.inf,
                         min_samples_split, min_ig, max_thresholds, n_classes, all_leaves)

    if len(all_leaves) == 0:
        return np.asarray(indices), [(min_t, np.inf)]

    all_leaves.sort(key=_get_leaf_time)

    cdef int n_leaves = len(all_leaves)
    recent_leaf = all_leaves[n_leaves - 1]
    recent_indices = recent_leaf[0]

    cdef long[:] recent_y = np.asarray(y_full)[recent_indices]

    retained_intervals = [(recent_leaf[1], recent_leaf[2])]
    retained_indices_lists = [recent_indices]

    cdef double z_score
    for i in range(n_leaves - 1):
        leaf = all_leaves[i]
        hist_indices = leaf[0]
        if len(hist_indices) == 0:
            continue

        hist_y = np.asarray(y_full)[hist_indices]
        z_score = fast_mwu_p_value(recent_y, hist_y)

        if z_score < mwu_alpha:
            retained_intervals.append((leaf[1], leaf[2]))
            retained_indices_lists.append(hist_indices)

    if len(retained_indices_lists) > 1:
        final_indices = np.concatenate(retained_indices_lists)
    else:
        final_indices = retained_indices_lists[0]

    return final_indices, retained_intervals