"""Thin token <-> integer-id adapter so real text can feed the text-agnostic core.

`markov_cache.py` only ever sees lists of integer symbols. This module is the only
place that knows about text: it maps tokens -> ids and back (with a round-trip
guarantee), and chops an id stream into fixed-length "documents" so the cache
resets per document, exactly as in stage 1.

Two tokenizations, deliberately spanning the two regimes from the dev plan:
  * char-level: each character is a token. Small V, contexts repeat -> friendly.
  * word-level: regex word/punctuation tokens. Large V, contexts sparse -> harsh.
"""
import re

_WORD_RE = re.compile(r"\w+|[^\w\s]")


def char_tokens(text):
    """Character-level tokens: the characters themselves."""
    return list(text)


def word_tokens(text):
    """Word-level tokens: words and standalone punctuation, lowercased."""
    return _WORD_RE.findall(text.lower())


TOKENIZERS = {"char": char_tokens, "word": word_tokens}


class TokenAdapter:
    """Closed-vocabulary mapping between tokens and contiguous integer ids.

    Built once from a token list; `V` is the vocabulary size to hand to the core
    models. `encode`/`decode` are exact inverses (see `roundtrip_ok`).
    """

    def __init__(self, tokens):
        self.itos = sorted(set(tokens))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.V = len(self.itos)

    def encode(self, tokens):
        return [self.stoi[t] for t in tokens]

    def decode(self, ids):
        return [self.itos[i] for i in ids]

    def roundtrip_ok(self, tokens):
        return self.decode(self.encode(tokens)) == list(tokens)


def to_documents(ids, doc_len):
    """Split a flat id stream into consecutive doc_len-sized documents.

    The trailing remainder is dropped so every document has equal length (keeps
    the per-position warm-up buckets clean)."""
    n = (len(ids) // doc_len) * doc_len
    return [ids[i:i + doc_len] for i in range(0, n, doc_len)]


def encode_text(text, level):
    """Convenience: text -> (adapter, full id stream, tokens) for one tokenization."""
    tokens = TOKENIZERS[level](text)
    adapter = TokenAdapter(tokens)
    return adapter, adapter.encode(tokens), tokens
