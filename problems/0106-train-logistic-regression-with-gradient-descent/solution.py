import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    X = np.column_stack([np.ones(len(X)), X])
    theta = np.zeros(X.shape[1])
    losses = []

    for _ in range(iterations):
        p = 1 / (1 + np.exp(-(X @ theta)))

        safe_p = np.clip(p, 1e-15, 1 - 1e-15)
        loss = -np.sum(y * np.log(safe_p) + (1 - y) * np.log(1 - safe_p))
        losses.append(round(float(loss), 4))

        theta = theta - learning_rate * X.T @ (p - y)

    return theta.round(4).tolist(), losses