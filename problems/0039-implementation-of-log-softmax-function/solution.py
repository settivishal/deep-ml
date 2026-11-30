import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    m = max(scores)
    exps = [np.exp(s - m) for s in scores]
    total = sum(exps)

    return [(z - m) - np.log(total) for z in scores]