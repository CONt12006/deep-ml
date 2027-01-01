import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    folds = np.array_split(indices, k)

    result = []
    for i in range(k):
        test = folds[i]
        train = np.concatenate(folds[:i] + folds[i+1:])
        result.append((train.tolist(), test.tolist()))

    return result