"""Embedding helpers with portability and optional caching."""

from __future__ import annotations

import json
import logging
import warnings
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Callable, Iterable

import numpy as np

logger = logging.getLogger(__name__)

Backend = Callable[[list[str]], np.ndarray]


class EmbeddingCache:
    """Lightweight on-disk cache for embeddings.

    Embeddings are keyed by the text content, the selected backend, and the
    model name to avoid collisions. The cache is stored in JSON for
    portability and located at ``~/.hr_ranking_cache/embeddings.json`` by
    default.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else Path.home() / ".hr_ranking_cache" / "embeddings.json"
        self._lock = Lock()
        self._store: dict[str, list[float]] | None = None

    def _ensure_loaded(self) -> None:
        if self._store is not None:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                self._store = json.loads(self.path.read_text())
            except Exception:
                # Broken cache files should not break ranking; reset instead.
                self._store = {}
        else:
            self._store = {}

    def _key(self, text: str, model_name: str, backend: str) -> str:
        digest = sha256()
        digest.update(backend.encode("utf-8"))
        digest.update(b"::")
        digest.update(model_name.encode("utf-8"))
        digest.update(b"::")
        digest.update(text.encode("utf-8"))
        return digest.hexdigest()

    def get(self, text: str, model_name: str, backend: str) -> np.ndarray | None:
        self._ensure_loaded()
        assert self._store is not None

        key = self._key(text, model_name, backend)
        value = self._store.get(key)
        if value is None:
            return None
        return np.array(value, dtype=np.float32)

    def set(self, text: str, model_name: str, backend: str, embedding: np.ndarray) -> None:
        self._ensure_loaded()
        assert self._store is not None

        key = self._key(text, model_name, backend)
        self._store[key] = embedding.astype(np.float32).tolist()
        tmp_path = self.path.with_suffix(".tmp")
        with self._lock:
            tmp_path.write_text(json.dumps(self._store))
            tmp_path.replace(self.path)


def _normalize(embeddings: np.ndarray) -> np.ndarray:
    """Return embeddings normalized to unit length."""

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embeddings / norms


def _load_sentence_transformer(model_name: str) -> Backend:
    """Load a SentenceTransformer model if available."""

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError("sentence-transformers is not installed") from exc

    model = SentenceTransformer(model_name)

    def encode(texts: list[str]) -> np.ndarray:
        embeddings = model.encode(texts, convert_to_numpy=True)
        return _normalize(embeddings)

    return encode


def _load_tfidf() -> Backend:
    """Load a HashingVectorizer backend for maximum portability."""

    try:
        from sklearn.feature_extraction.text import HashingVectorizer
    except Exception:
        # Provide a minimal pure-Python HashingVectorizer fallback to avoid
        # dependency on compiled sklearn wheel when the environment has
        # incompatible NumPy/Sklearn binaries. This is a simple hashing
        # approach suitable for local testing — for production, prefer the
        # sklearn implementation.
        class HashingVectorizer:
            def __init__(self, n_features=2**15, alternate_sign=False, norm=None, ngram_range=(3, 5), analyzer='char_wb'):
                self.n_features = n_features
                self.alternate_sign = alternate_sign
                self.norm = norm
                self.ngram_min = ngram_range[0]
                self.ngram_max = ngram_range[1]
                self.analyzer = analyzer

            def _char_ngrams(self, text: str) -> Iterable[str]:
                text = text or ""
                tokens = []
                nmin = self.ngram_min
                nmax = self.ngram_max
                padded = f" {text} "
                for n in range(nmin, nmax + 1):
                    for i in range(len(padded) - n + 1):
                        tokens.append(padded[i : i + n])
                return tokens

            def transform(self, texts: list[str]):
                import numpy as _np

                mat = _np.zeros((len(texts), self.n_features), dtype=_np.float32)
                for ridx, txt in enumerate(texts):
                    for token in self._char_ngrams(txt):
                        key = (hash(token) & (self.n_features - 1))
                        mat[ridx, key] += 1.0
                return mat

    # HashingVectorizer avoids a corpus-dependent vocabulary so that
    # embeddings are stable across calls and safe to cache. A larger feature
    # space with bigrams captures more nuance between similar resumes to avoid
    # ties when only the fallback backend is available.
    vectorizer = HashingVectorizer(
        n_features=2**15,
        alternate_sign=False,
        norm=None,
        ngram_range=(3, 5),
        analyzer="char_wb",
    )

    def encode(texts: list[str]) -> np.ndarray:
        matrix = vectorizer.transform(texts)
        # sklearn HashingVectorizer returns a sparse matrix that has `toarray()`.
        # Our pure-Python fallback returns a numpy array directly. Handle both.
        if hasattr(matrix, "toarray"):
            matrix = matrix.astype(np.float32).toarray()
        else:
            matrix = matrix.astype(np.float32)
        return _normalize(matrix)

    return encode


@lru_cache(maxsize=4)
def _select_backend(model_name: str, backend: str = "auto") -> tuple[Backend, str]:
    """Choose an embedding backend.

    Parameters
    ----------
    model_name:
        Name of the SentenceTransformer model to load when using that backend.
    backend:
        "auto" (default) tries SentenceTransformers first, and falls back to
        TF-IDF when a dependency problem occurs. Explicit values are
        "sentence-transformer" and "tfidf".
    """

    backend = backend.lower()
    if backend not in {"auto", "sentence-transformer", "tfidf"}:
        raise ValueError("backend must be 'auto', 'sentence-transformer', or 'tfidf'")

    if backend == "tfidf":
        return _load_tfidf(), "tfidf"

    if backend == "sentence-transformer":
        return _load_sentence_transformer(model_name), "sentence-transformer"

    try:
        return _load_sentence_transformer(model_name), "sentence-transformer"
    except Exception as exc:  # pragma: no cover - defensive fallback
        warnings.warn(
            "Falling back to TF-IDF embeddings because a transformer backend "
            f"is unavailable ({exc}). Install `sentence-transformers` and its "
            "dependencies (e.g., torch) for higher quality embeddings.",
            RuntimeWarning,
        )
        logger.debug("Transformer backend unavailable, using TF-IDF", exc_info=exc)
        return _load_tfidf(), "tfidf"


def embed_texts(
    texts: Iterable[str],
    model_name: str = "all-MiniLM-L6-v2",
    backend: str = "auto",
    cache: EmbeddingCache | None = None,
) -> np.ndarray:
    """Return normalized embeddings for a list of texts.

    The default "auto" backend attempts to use SentenceTransformers if the
    library (and its dependencies like PyTorch) are installed, and falls back to
    a portable TF-IDF embedding otherwise.
    """

    texts = list(texts)
    encoder, resolved_backend = _select_backend(model_name, backend)

    if cache is None or resolved_backend == "tfidf":
        return encoder(texts)

    cached_vectors: list[np.ndarray | None] = []
    missing_indices: list[int] = []
    for idx, text in enumerate(texts):
        cached = cache.get(text, model_name=model_name, backend=resolved_backend)
        cached_vectors.append(cached)
        if cached is None:
            missing_indices.append(idx)

    if missing_indices:
        missing_texts = [texts[idx] for idx in missing_indices]
        new_embeddings = encoder(missing_texts)
        for idx, embedding in zip(missing_indices, new_embeddings):
            cache.set(
                texts[idx],
                model_name=model_name,
                backend=resolved_backend,
                embedding=embedding,
            )
            cached_vectors[idx] = embedding

    return np.vstack(cached_vectors)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two normalized vectors."""

    return float(np.dot(a, b))
