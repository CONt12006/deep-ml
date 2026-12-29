import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    
    z = np.array(features) @ np.array(weights) + bias
    p = 1 / (1 + np.exp(-z))
    mse = np.mean((p - np.array(labels)) ** 2)

    return np.round(p, 4).tolist(), round(float(mse), 4)