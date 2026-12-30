import numpy as np

def k_nearest_neighbors(points, query_point, k):
    if not points:
        return []

    diff = np.array(points) - np.array(query_point)
    distances = np.sqrt(np.sum(diff ** 2, axis=1))
    indices = np.argsort(distances, kind="stable")[:k]

    return [points[i] for i in indices]