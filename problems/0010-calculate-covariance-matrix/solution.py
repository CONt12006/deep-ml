import numpy as np

def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    X = np.array(vectors)
    Xc = X - X.mean(axis=1, keepdims=True)
    cov = Xc @ Xc.T / (X.shape[1] - 1)
    return cov.tolist()