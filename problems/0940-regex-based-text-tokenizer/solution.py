import re

def tokenize_text(text: str) -> list:
    """
    Split raw text into tokens using regex-based splitting on whitespace
    and punctuation. Returns a list of non-empty stripped tokens.
    """
    pieces = re.split(r'(--|[,.:;?_!"()\']|\s+)', text)
    tokens = [p.strip() for p in pieces]
    return [t for t in tokens if t]