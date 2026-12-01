import math

def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    total = 0
    for p1, p2 in zip(a, b):
        total += (p2 - p1) ** 2
    return total ** (1/2)
