def average_speed(speeds):
    # speeds: one per leg, in km/h; every leg is the same distance
    # return one speed for the whole trip
    n = len(speeds)
    total_time = sum(1/s for s in speeds)
    return n/total_time
