import numpy as np

def prelu_forward(x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    return np.where(x > 0, x, x * alpha)


def prelu_backward(x: np.ndarray, alpha: float, grad_output: np.ndarray) -> tuple[np.ndarray, float]:
    grad_x = grad_output * np.where(x > 0, 1.0, alpha)
    grad_alpha = float(np.sum(grad_output * np.where(x > 0, 0.0, x)))
    return grad_x, grad_alpha