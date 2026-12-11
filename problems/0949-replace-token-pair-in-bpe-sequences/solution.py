def replace_pair(sequences, pair, new_id):
    # Your code here
    a, b = pair
    result = []

    for seq in sequences:
        out = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == a and seq[i+1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1

        result.append(out)

    return result