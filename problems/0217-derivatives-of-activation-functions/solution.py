import math

def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    # Your code here
    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    def relu(x):
        return 1 if x > 0 else 0

    sig = sigmoid(x)*(1 - sigmoid(x))

    tanh = 1 - math.tanh(x)**2

    rel = relu(x)

    return {'sigmoid': sig, 'tanh': tanh, 'relu': rel}