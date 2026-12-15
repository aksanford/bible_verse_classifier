"""NumPy-only inference for the KJV-vs-WEB classifier.

The Keras model is Embedding -> GlobalAveragePooling1D -> Dense(ReLU) ->
Dropout -> Dense(softmax). Dropout is a no-op at inference, and averaging
commutes with the first Dense layer's matrix product, so the embedding table
and first kernel are folded into one ``(vocab, dense_units)`` matrix by
``scripts/export_app_assets.py``. That keeps the app free of TensorFlow, so it
runs in the browser under Pyodide/Shinylive.

Inference reproduces Keras exactly, including its quirks:

* ``TextVectorization`` lower-cases and strips ASCII punctuation (so *God's*
  becomes *gods*), splits on whitespace, maps unknown words to index 1 and
  pads/truncates to 100 tokens with index 0;
* the Embedding layer has no mask, so the average runs over all 100 positions,
  padding included.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Keras' default `lower_and_strip_punctuation` pattern.
_KERAS_PUNCT = re.compile(r'[!"#$%&()\*\+,\-\./:;<=>?@\[\\\]^_`{|}~\']')
# Cleaning applied in R before the text reached Keras (r/bible_clean.qmd):
# WEB footnotes in {braces} are dropped and non-word characters removed.
_FOOTNOTE = re.compile(r"\{[^}]*\}")
_NON_WORD = re.compile(r"[^\w\s'\-]")

PAD, OOV = 0, 1


def clean(text: str) -> str:
    """Raw verse text -> the string Keras' vectoriser would have produced."""
    text = _FOOTNOTE.sub("", text)
    text = _NON_WORD.sub("", text)
    text = _KERAS_PUNCT.sub("", text.lower())
    return " ".join(text.split())


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


@dataclass
class Prediction:
    label: str
    confidence: float
    p_kjv: float
    tokens: list[str]
    token_ids: np.ndarray
    p_kjv_without: np.ndarray  # P(KJV) with each word replaced by padding
    influence: np.ndarray  # drop in log-odds of KJV when each word is removed (positive = pushes towards KJV)
    truncated: bool


class Predictor:
    def __init__(self, model_dir: Path | str):
        model_dir = Path(model_dir)
        w = np.load(model_dir / "weights.npz")
        self.proj = w["proj"].astype(np.float32)  # (vocab, dense) = embedding @ W1
        self.b1 = w["b1"].astype(np.float32)
        self.w2 = w["w2"].astype(np.float32)
        self.b2 = w["b2"].astype(np.float32)
        self.seq_length = int(w["seq_length"])
        self.classes = [str(c) for c in w["classes"]]
        vocab = (model_dir / "vocab.txt").read_text(encoding="utf-8").split("\n")
        self.index = {word: i for i, word in enumerate(vocab) if i > OOV}

    def vectorize(self, cleaned: str) -> np.ndarray:
        ids = np.full(self.seq_length, PAD, dtype=np.int64)
        toks = cleaned.split()[: self.seq_length]
        ids[: len(toks)] = [self.index.get(t, OOV) for t in toks]
        return ids

    def proba(self, ids: np.ndarray) -> np.ndarray:
        """Class probabilities for a ``(n, seq_length)`` or ``(seq_length,)`` id array."""
        ids = np.atleast_2d(ids)
        h = np.maximum(self.proj[ids].mean(axis=1) + self.b1, 0.0)
        z = h @ self.w2 + self.b2
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def predict(self, text: str) -> Prediction:
        cleaned = clean(text)
        words = cleaned.split()
        ids = self.vectorize(cleaned)
        n = min(len(words), self.seq_length)
        kjv = self.classes.index("KJV")

        # Leave-one-out: replace each word with padding and re-score.
        variants = np.repeat(ids[None, :], n + 1, axis=0)
        variants[np.arange(1, n + 1), np.arange(n)] = PAD
        p = self.proba(variants)[:, kjv]

        probs = self.proba(ids)[0]
        best = int(probs.argmax())
        return Prediction(
            label=self.classes[best],
            confidence=float(probs[best]),
            p_kjv=float(probs[kjv]),
            tokens=words[:n],
            token_ids=ids[:n],
            p_kjv_without=p[1:],
            influence=_logit(p[0]) - _logit(p[1:]),
            truncated=len(words) > self.seq_length,
        )
