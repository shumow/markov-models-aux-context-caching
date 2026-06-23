"""Fetch a public-domain Project Gutenberg book and strip its license boilerplate.

Keeps corpora OUT of the repo (data/ is gitignored): the experiments call
`ensure_corpus()`, which downloads on first use and caches the cleaned text.

Cleaning removes the "*** START/END OF THE PROJECT GUTENBERG EBOOK ***" wrapper
so the model sees prose, not the license header.
"""
import os
import re
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# A couple of small, well-known public-domain books (Gutenberg ebook ids).
BOOKS = {
    "pride_and_prejudice": 1342,
    "alice": 11,
}

_START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                    re.IGNORECASE | re.DOTALL)
_END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                  re.IGNORECASE | re.DOTALL)


def _strip_boilerplate(raw):
    """Return the prose between the Gutenberg START/END markers (best-effort)."""
    s = _START.search(raw)
    e = _END.search(raw)
    body = raw[s.end():e.start()] if s and e else raw
    return body.strip() + "\n"


def _download(book_id):
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def ensure_corpus(name="pride_and_prejudice"):
    """Path to the cleaned text for `name`, downloading + caching if needed."""
    if name not in BOOKS:
        raise ValueError(f"unknown book {name!r}; known: {sorted(BOOKS)}")
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{name}.txt")
    if not os.path.exists(path):
        print(f"  downloading {name} (gutenberg #{BOOKS[name]}) ...")
        cleaned = _strip_boilerplate(_download(BOOKS[name]))
        with open(path, "w", encoding="utf-8") as f:
            f.write(cleaned)
        print(f"  saved -> {path}  ({len(cleaned):,} chars)")
    return path


if __name__ == "__main__":
    for nm in BOOKS:
        p = ensure_corpus(nm)
        print(f"{nm}: {os.path.getsize(p):,} bytes")
