import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    points = np.array(points, dtype=float)
    centroids = np.array(initial_centroids, dtype=float)

    for _ in range(max_iterations):
        # расстояния от каждой точки до каждого центра, форма (n, k)
        dist = np.linalg.norm(points[:, None] - centroids[None], axis=2)
        labels = dist.argmin(axis=1)

        new_centroids = centroids.copy()
        for i in range(k):
            cluster = points[labels == i]
            if len(cluster) > 0:          # пустой кластер оставляет старый центр
                new_centroids[i] = cluster.mean(axis=0)

        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids

    final_centroids = [tuple(c) for c in np.round(centroids, 4).tolist()]
    return final_centroids