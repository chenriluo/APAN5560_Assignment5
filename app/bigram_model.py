# app/bigram_model.py
from __future__ import annotations

from collections import defaultdict, Counter
from typing import List, Tuple, Optional
import random
import re
import math

# Optional deps for embeddings
try:
    import numpy as np
    _HAS_NUMPY = True
except Exception:  # pragma: no cover
    _HAS_NUMPY = False

# ======================
# Tokenizer (very simple)
# ======================
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")

def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# =========================
# Part A: Bigram LM (simple)
# =========================
class BigramModel:
    """
    Minimal bigram language model compatible with your existing main.py:
        bigram_model = BigramModel(corpus)
        bigram_model.generate_text(start_word, length)

    - Adds <s> and </s> boundaries
    - Maximum-likelihood bigram probabilities
    - Random sampling for generation
    """

    def __init__(self, corpus: List[str]) -> None:
        self.bigram_counts = defaultdict(Counter)   # w1 -> Counter(w2 -> count)
        self.unigram_counts = Counter()             # w -> count
        self.total_tokens = 0

        for sentence in corpus:
            toks = ["<s>"] + _tokenize(sentence) + ["</s>"]
            self.total_tokens += max(0, len(toks) - 2)
            for w1, w2 in zip(toks, toks[1:]):
                self.bigram_counts[w1][w2] += 1
                self.unigram_counts[w1] += 1
        # Ensure last token also counted in unigram space
        self.unigram_counts["</s>"] += sum(1 for s in corpus)

    def _next_distribution(self, word: str) -> List[Tuple[str, float]]:
        """
        Return list of (next_word, probability) for a given word.
        If `word` unseen, back off to global unigram distribution.
        """
        word = word.lower()
        if word in self.bigram_counts and self.bigram_counts[word]:
            counts = self.bigram_counts[word]
            total = sum(counts.values())
            return [(w2, c / total) for w2, c in counts.items()]
        # backoff: use unigram (excluding <s>)
        total_uni = sum(c for w, c in self.unigram_counts.items() if w != "<s>")
        return [(w, c / total_uni) for w, c in self.unigram_counts.items() if w != "<s>"]

    def generate_text(self, start_word: str, length: int = 20) -> str:
        """
        Generate a sequence starting from `start_word`.
        Stops early if `</s>` is produced or no outgoing bigrams exist.
        """
        current = start_word.lower()
        out = [current] if current not in {"<s>", "</s>"} else []
        for _ in range(max(1, length - (0 if out else 1))):
            dist = self._next_distribution(current)
            if not dist:
                break
            words, probs = zip(*dist)
            # Normalize just in case
            s = sum(probs)
            probs = [p / s for p in probs]
            nxt = random.choices(words, weights=probs, k=1)[0]
            if nxt == "</s>":
                break
            out.append(nxt)
            current = nxt
        return " ".join(out)

    # (Optional) helpers you may want later:
    def next_topk(self, word: str, k: int = 5) -> List[Tuple[str, float]]:
        """Top-k next-word candidates by probability."""
        dist = sorted(self._next_distribution(word), key=lambda x: x[1], reverse=True)
        return dist[:k]

    def score(self, text: str) -> float:
        """
        Average negative log-probability (cross-entropy) of a sentence under the model.
        """
        toks = ["<s>"] + _tokenize(text) + ["</s>"]
        nll = 0.0
        n = 0
        for w1, w2 in zip(toks, toks[1:]):
            dist = dict(self._next_distribution(w1))
            p = dist.get(w2, 1e-12)
            nll += -math.log(p)
            n += 1
        return nll / max(1, n)


# ==========================================
# Part B: Word/Sentence embeddings (spaCy)
# ==========================================
# These mirror a typical “word embeddings” notebook:
# - calculate_embedding(word) -> vector
# - calculate_similarity(w1, w2) -> cosine
# - sentence_embedding(text) -> average of token vectors
# - sentence_similarity(s1, s2) -> cosine
# - analogy(a, b, c) -> nearest words to b - a + c

_SPACY_NLP = None
_SPACY_MODEL_USED = None

def _load_spacy():
    """
    Lazy-load a spaCy English model. Tries lg -> md -> sm.
    Note: 'sm' often has zero vectors; results may be poor.
    """
    global _SPACY_NLP, _SPACY_MODEL_USED
    if _SPACY_NLP is not None:
        return _SPACY_NLP

    try:
        import spacy
    except Exception:
        raise RuntimeError(
            "spaCy not installed. Install with:\n"
            "  uv add spacy numpy\n"
            "and download a model, e.g.:\n"
            "  uv run python -m spacy download en_core_web_lg"
        )

    for name in ("en_core_web_lg", "en_core_web_md", "en_core_web_sm"):
        try:
            _SPACY_NLP = spacy.load(name)
            _SPACY_MODEL_USED = name
            break
        except Exception:
            continue

    if _SPACY_NLP is None:
        raise RuntimeError(
            "No English spaCy model found. Install one of: en_core_web_lg / md / sm.\n"
            "Example:\n  uv run python -m spacy download en_core_web_lg"
        )
    return _SPACY_NLP


def _require_numpy():
    if not _HAS_NUMPY:
        raise RuntimeError(
            "NumPy not installed. Install with:\n  uv add numpy"
        )

def _cosine(a, b) -> float:
    _require_numpy()
    a = a.astype(float)
    b = b.astype(float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---- Public embedding utilities ----

def calculate_embedding(word: str):
    """
    Return a vector for a single word using spaCy’s model.
    Warning: with 'sm', vectors may be zero.
    """
    _require_numpy()
    nlp = _load_spacy()
    return nlp(word).vector


def calculate_similarity(word1: str, word2: str) -> float:
    """
    Cosine similarity between two words using spaCy vectors.
    """
    _require_numpy()
    nlp = _load_spacy()
    v1 = nlp(word1).vector
    v2 = nlp(word2).vector
    return _cosine(v1, v2)


def sentence_embedding(text: str):
    """
    Simple sentence embedding = mean of token vectors that have vectors.
    Falls back to zeros if none of the tokens have vectors.
    """
    _require_numpy()
    nlp = _load_spacy()
    doc = nlp(text)
    vecs = [t.vector for t in doc if getattr(t, "has_vector", False)]
    if not vecs:
        dim = getattr(nlp.vocab, "vectors_length", 300) or 300
        return np.zeros((dim,), dtype=float)
    return np.mean(np.stack(vecs, axis=0), axis=0)


def sentence_similarity(s1: str, s2: str) -> float:
    _require_numpy()
    v1 = sentence_embedding(s1)
    v2 = sentence_embedding(s2)
    return _cosine(v1, v2)


def analogy(a: str, b: str, c: str, topn: int = 10) -> List[Tuple[str, float]]:
    """
    Find words closest to (b - a + c) by cosine similarity over spaCy vocab.
    Excludes the query words themselves.
    """
    _require_numpy()
    nlp = _load_spacy()
    target = nlp(b).vector - nlp(a).vector + nlp(c).vector

    words = []
    vecs = []
    for lex in nlp.vocab:
        if getattr(lex, "has_vector", False) and lex.is_alpha and len(lex.text) > 1:
            words.append(lex.text)
            vecs.append(lex.vector)
    if not vecs:
        return []

    M = np.stack(vecs, axis=0)
    norms = np.linalg.norm(M, axis=1) * np.linalg.norm(target)
    sims = (M @ target) / np.where(norms == 0, 1e-12, norms)

    block = {a.lower(), b.lower(), c.lower()}
    idxs = np.argsort(-sims)
    results: List[Tuple[str, float]] = []
    for i in idxs:
        w = words[i]
        if w.lower() in block:
            continue
        results.append((w, float(sims[i])))
        if len(results) >= topn:
            break
    return results

