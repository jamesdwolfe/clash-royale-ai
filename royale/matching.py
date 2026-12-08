"""Minimum-cost one-to-one association with explicit unmatched detections."""
import numpy as np


def associate(costs, unmatched):
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 2 or not np.isfinite(unmatched) or unmatched <= 0 or np.isnan(costs).any():
        raise ValueError("Invalid association costs")
    n, original = costs.shape
    if not n or not original:
        return []
    matrix = np.concatenate((np.where(np.isfinite(costs), costs, unmatched * (n + 2)),
                             np.full((n, n), unmatched)), axis=1)
    m = matrix.shape[1]
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0], j = i, 0
        minimum, used = np.full(m + 1, np.inf), np.zeros(m + 1, dtype=bool)
        while True:
            used[j] = True
            row = p[j]
            available = np.flatnonzero(~used[1:]) + 1
            current = matrix[row - 1, available - 1] - u[row] - v[available]
            better = current < minimum[available]
            minimum[available[better]] = current[better]
            way[available[better]] = j
            nxt = int(available[np.argmin(minimum[available])])
            delta = minimum[nxt]
            u[p[used]] += delta
            v[used] -= delta
            minimum[~used] -= delta
            j = nxt
            if p[j] == 0:
                break
        while j:
            previous = way[j]
            p[j] = p[previous]
            j = previous
    return [(int(p[j] - 1), j - 1) for j in range(1, original + 1)
            if p[j] and costs[p[j] - 1, j - 1] < unmatched]
