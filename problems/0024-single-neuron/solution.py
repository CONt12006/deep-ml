import math

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    probabilities = []
    errors = []

    for x, label in zip(features, labels):
        z = sum(w * xi for w, xi in zip(weights, x)) + bias
        p = 1 / (1 + math.exp(-z))

        probabilities.append(round(p, 4))
        errors.append((p - label) ** 2)

    mse = round(sum(errors) / len(errors), 4)

    return probabilities, mse