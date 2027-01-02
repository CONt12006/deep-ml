import math
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    counts = Counter(labels)  # {'Yes': 2, 'No': 1}
    entropy = 0.0

    for i in counts.values():
        p = i / len(labels)
        entropy -= p * math.log2(p)
    return entropy


def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    labels = [e[target_attr] for e in examples]
    before = calculate_entropy(labels)

    after = 0
    for value in set(e[attr] for e in examples):
        subset = [e for e in examples if e[attr] == value]
        sub_labels = [e[target_attr] for e in subset]
        weight = len(subset) / len(examples)
        after += weight * calculate_entropy(sub_labels)

    return before - after


def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    counts = Counter([e[target_attr] for e in examples])
    mx = max(counts.values())
    otv = [i for i in counts if mx == counts[i]]
    return min(otv)


def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    if len(attributes) == 0:
        return majority_class(examples, target_attr)
    if len(Counter([e[target_attr] for e in examples])) == 1:
        return majority_class(examples, target_attr)

    best = max(attributes, key=lambda a: calculate_information_gain(examples, a, target_attr))
    tree = {best: {}}
    remaining = [a for a in attributes if a != best]

    for value in sorted(set(e[best] for e in examples)):
        subset = [e for e in examples if e[best] == value]
        tree[best][value] = learn_decision_tree(subset, remaining, target_attr)

    return tree
    


