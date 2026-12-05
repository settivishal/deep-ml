import re

def encode(text, vocab):
    pieces = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    tokens = [p.strip() for p in pieces if p.strip()]
    return [vocab[t] for t in tokens]

def decode(ids, vocab):
    inv = {i: t for t, i in vocab.items()}
    s = " ".join(inv[i] for i in ids)
    return re.sub(r'\s+([,.?!"()\'])', r'\1', s)