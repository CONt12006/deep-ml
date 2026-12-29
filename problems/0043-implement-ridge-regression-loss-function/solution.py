import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    return np.mean((y - X @ w)**2) + alpha * sum(w[i]**2 for i in range(len(w)))
