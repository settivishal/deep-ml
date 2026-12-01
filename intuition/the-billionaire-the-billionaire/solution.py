def typical_person(salaries):
    # salaries: one number per person in the room, in thousands
    # return the salary of a typical person
    s = sorted(salaries)
    n = len(s)
    mid = n // 2
    if n%2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid])/2
