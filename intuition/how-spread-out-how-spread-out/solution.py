def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    n = len(values)
    mean = sum(values)/n
    var = sum((v - mean) ** 2 for v in values) / n
    return var ** 0.5
