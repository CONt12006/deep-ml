import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """

    if (method == "batch"):
        for _ in range(n_epochs):
            Q = (2 * (X @ weights - y) @ X) / len(y)
            weights = weights - learning_rate * Q
        return weights
    elif (method == "stochastic"):
        for _ in range(n_epochs):
            for i in range(len(y)):
                r = X[i] @ weights - y[i]
                g = 2 * r * X[i]
                weights = weights - learning_rate * g
        return weights
    else:
        for _ in range(n_epochs):
            for start in range(0, len(y), batch_size):
                X_b = X[start:start + batch_size]
                y_b = y[start:start + batch_size]
                g = 2 * (X_b @ weights - y_b) @ X_b / len(y_b)
                weights = weights - learning_rate * g
        return weights
