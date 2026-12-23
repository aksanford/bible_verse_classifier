"""Pretrained word vectors for the ground-up network (experiment phase 2).

The network's ``Embedding`` layer can start from pretrained vectors instead of
random weights, either frozen or fine-tuned. Sources used in the experiment:

* GloVe text files (``glove.6B.300d.txt``, ``glove.840B.300d.txt``);
* fastText ``.vec`` text files, or ``.bin`` models for subword vectors of any
  word (needs ``gensim``);
* word2vec / fastText trained here on Bible text (needs ``gensim``).

Large vector files are read in one streaming pass that keeps only the words in
the model's vocabulary, so a 5 GB file needs a few MB of memory. The result
can be cached with :func:`save_vectors` (for example on Google Drive).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from . import config


def _open_text(path: Path, member: str | None = None):
    if path.suffix == ".zip":
        zf = zipfile.ZipFile(path)
        name = member or next(n for n in zf.namelist() if n.endswith((".txt", ".vec")))
        return io.TextIOWrapper(zf.open(name), encoding="utf-8", errors="ignore")
    return path.open(encoding="utf-8", errors="ignore")


def read_word_vectors(
    path: Path | str, vocab: Iterable[str], lowercase: bool = True, member: str | None = None
) -> dict[str, np.ndarray]:
    """Read GloVe/fastText text vectors (optionally inside a ``.zip``) for ``vocab`` only.

    With ``lowercase``, file entries are matched in lowercase and the first
    occurrence wins; files are sorted by frequency, so that is the most common
    casing. A fastText header line (``count dim``) is skipped.
    """
    wanted = set(vocab)
    found: dict[str, np.ndarray] = {}
    with _open_text(Path(path), member) as fh:
        for i, line in enumerate(fh):
            parts = line.rstrip().split(" ")
            if i == 0 and len(parts) == 2:
                continue  # fastText header
            word = parts[0].lower() if lowercase else parts[0]
            if word in wanted and word not in found:
                try:
                    found[word] = np.asarray(parts[1:], dtype=np.float32)
                except ValueError:  # GloVe 840B has a few entries with spaces in the token
                    continue
            if len(found) == len(wanted):
                break
    return found


def fasttext_bin_vectors(path: Path | str, vocab: Iterable[str]) -> dict[str, np.ndarray]:
    """Subword vectors from a fastText ``.bin`` model: every word gets a vector."""
    from gensim.models.fasttext import load_facebook_vectors

    kv = load_facebook_vectors(str(path))
    return {w: kv.get_vector(w).astype(np.float32) for w in vocab}


def train_bible_vectors(
    texts: Iterable[str],
    dim: int = 300,
    method: str = "word2vec",
    seed: int = config.BEST_SEED,
    epochs: int = 10,
    min_count: int = 2,
):
    """Train word2vec (skip-gram) or fastText vectors on unlabelled verse text.

    Returns gensim ``KeyedVectors``. Pass only text the model may see: in
    cross-validation, the fold's training verses plus the extra ASV and YLT text,
    never the fold's validation verses or the test set.
    """
    from gensim.models import FastText, Word2Vec

    sentences = [t.split() for t in texts]
    cls = {"word2vec": Word2Vec, "fasttext": FastText}[method]
    model = cls(sentences, vector_size=dim, window=5, min_count=min_count, sg=1, epochs=epochs, seed=seed, workers=1)
    return model.wv


def embedding_matrix(
    vocab: Sequence[str],
    vectors: Mapping[str, np.ndarray] | Callable[[str], np.ndarray | None],
    dim: int,
    seed: int = config.BEST_SEED,
) -> tuple[np.ndarray, float]:
    """Matrix aligned with a ``TextVectorization`` vocabulary, plus coverage.

    Row 0 (padding) is zeros. Words without a vector, including the
    out-of-vocabulary token at index 1, get small random vectors scaled to the
    found vectors' spread. Coverage is the share of real words (index 2 on)
    that were found.
    """
    get = vectors.get if isinstance(vectors, Mapping) else vectors
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray | None] = [None, None] + [get(w) for w in vocab[2:]]
    found = [r for r in rows if r is not None]
    scale = float(np.std(np.stack(found))) if found else 0.1
    matrix = rng.normal(0.0, scale, size=(len(vocab), dim)).astype(np.float32)
    matrix[0] = 0.0
    for i, r in enumerate(rows):
        if r is not None:
            matrix[i] = r
    coverage = len(found) / max(1, len(vocab) - 2)
    return matrix, coverage


def save_vectors(vectors: Mapping[str, np.ndarray], path: Path | str) -> None:
    """Cache a word -> vector mapping as a compressed ``.npz``."""
    words = list(vectors)
    np.savez_compressed(path, words=np.array(words), vectors=np.stack([vectors[w] for w in words]))


def load_vectors(path: Path | str) -> dict[str, np.ndarray]:
    """Inverse of :func:`save_vectors`."""
    data = np.load(path, allow_pickle=False)
    return dict(zip(data["words"].tolist(), data["vectors"]))


def build_pretrained_model(
    matrix: np.ndarray,
    params: Mapping = config.BEST_PARAMS,
    trainable: bool = False,
    learned_dim: int = 0,
    num_classes: int = 2,
):
    """The ground-up network with its embedding initialised from ``matrix``.

    ``trainable=False`` freezes the pretrained vectors. ``learned_dim > 0``
    concatenates a second, randomly initialised embedding of that size that is
    always trained (run P5: pretrained meaning plus version-specific signal).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(config.SEQ_LENGTH,), dtype="int64")
    x = layers.Embedding(
        matrix.shape[0],
        matrix.shape[1],
        embeddings_initializer=keras.initializers.Constant(matrix),
        trainable=trainable,
        name="embedding",
    )(inputs)
    if learned_dim:
        learned = layers.Embedding(matrix.shape[0], learned_dim, name="embedding_learned")(inputs)
        x = layers.Concatenate()([x, learned])
    x = layers.GlobalAveragePooling1D(name="pool")(x)
    x = layers.Dense(params["dense_units"], activation="relu", name="dense")(x)
    x = layers.Dropout(params["dropout_rate"], name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
