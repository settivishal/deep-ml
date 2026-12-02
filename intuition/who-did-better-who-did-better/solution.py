def standout(score, class_scores):
    # score: one student's mark
    # class_scores: every mark in their class, theirs included
    # return how unusual it is: 0 = average, positive = above
    n = len(class_scores)
    mean = sum(class_scores)/n
    std = (sum((s - mean) ** 2 for s in class_scores) /n) ** 0.5
    if std == 0.0:
        return 0.0
    return (score - mean) / std
