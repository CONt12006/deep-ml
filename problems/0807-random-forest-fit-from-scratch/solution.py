import numpy as np

def random_forest_fit_predict(X_train, y_train, X_test, n_trees: int = 5, max_depth: int = 3, max_features: int = 2, seed: int = 0):
    """
    Train a random forest classifier and predict on X_test.
    Returns a list of integer class predictions.
    """
    X_train = np.array(X_train, dtype=float)
    y_train = np.array(y_train)
    rng = np.random.RandomState(seed)
    N, D = X_train.shape

    def majority(y):
        classes, counts = np.unique(y, return_counts=True)
        return int(classes[counts.argmax()])

    def gini(y):
        counts = np.unique(y, return_counts=True)[1]
        p = counts / len(y)
        return 1 - np.sum(p ** 2)

    def build(X, y, depth):
        if len(y) < 2 or depth == max_depth or len(np.unique(y)) == 1:
            return majority(y)

        features = rng.choice(D, size=min(max_features, D), replace=False)
        best_score, best = float("inf"), None

        for j in features:
            values = np.unique(X[:, j])
            for t in (values[:-1] + values[1:]) / 2:
                left = X[:, j] <= t
                score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / len(y)
                if score < best_score - 1e-12:
                    best_score, best = score, (j, t, left)

        if best is None:
            return majority(y)

        j, t, left = best
        left_tree = build(X[left], y[left], depth + 1)
        right_tree = build(X[~left], y[~left], depth + 1)
        return (j, t, left_tree, right_tree)

    def predict_one(node, x):
        while isinstance(node, tuple):
            j, t, left_tree, right_tree = node
            node = left_tree if x[j] <= t else right_tree
        return node

    trees = []
    for _ in range(n_trees):
        idx = rng.choice(N, size=N, replace=True)
        trees.append(build(X_train[idx], y_train[idx], 0))

    return [majority([predict_one(tree, x) for tree in trees]) for x in X_test]