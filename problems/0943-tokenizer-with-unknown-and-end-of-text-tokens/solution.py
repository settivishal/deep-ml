import re

def tokenize(vocab, text, mode):
    """
    vocab: dict[str, int] containing '<|unk|>' and '<|endoftext|>'
    text: str (if mode='encode') or list[int] (if mode='decode')
    mode: 'encode' or 'decode'
    """
    if mode == "encode":
        pieces = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        tokens = [p.strip() for p in pieces if p.strip()]
        unk = vocab["<|unk|>"]
        return [vocab.get(t, unk) for t in tokens]
    inv = {i: t for t, i in vocab.items()}
    s = " ".join(inv[i] for i in text)
    return re.sub(r'\s+([,.?!"()\':;])', r'\1', s)