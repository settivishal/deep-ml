import numpy as np

def compute_cross_entropy_loss(predicted_probs: np.ndarray, true_labels: np.ndarray, epsilon = 1e-15) -> float:
    # Your code here
    p = np.asarray(predicted_probs, dtype=float)
    y = np.asarray(true_labels, dtype=float)

    p = np.clip(p, epsilon, 1 - epsilon)
    per_sample = -np.sum(y * np.log(p), axis=1)

    return float(np.mean(per_sample))