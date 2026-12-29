import numpy as np

def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(w) * np.maximum(np.abs(w) - threshold, 0)

def l1_regularization_gradient_descent(X, y, alpha=0.1, learning_rate=0.01, max_iter=1000, tol=1e-4):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(max_iter):
        error = X @ w + b - y

        grad_w = X.T @ error / n_samples
        grad_b = np.mean(error)

        w_new = soft_threshold(w - learning_rate * grad_w, learning_rate * alpha)
        b = b - learning_rate * grad_b

        change = np.linalg.norm(w_new - w)
        w = w_new

        if change < tol:
            break

    return w, b