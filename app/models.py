"""Dependency-light model runtime for the app (NumPy only, so it runs under Pyodide).

``scripts/export_app_model.py`` writes a model as ``model.json`` (what kind of
model it is, how to show it, and its settings) plus a NumPy weights file. Two
kinds are supported, so the final model can be swapped in by re-exporting it:

* ``linear_ngram``: a linear classifier on word n-grams, such as NB-SVM or
  TF-IDF logistic regression (scikit-learn ``CountVectorizer`` /
  ``TfidfVectorizer`` features);
* ``keras_graph``: a Keras network built from Embedding, Conv1D, global
  pooling, Concatenate, Dense and Dropout layers (the original network and the
  phase 3/5 CNNs), evaluated layer by layer.

Every model takes cleaned text (see ``textclean.py``) and returns P(KJV).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from textclean import clean


# --------------------------------------------------------------------------- #
# Explanations (shared by every model)
# --------------------------------------------------------------------------- #
@dataclass
class Explanation:
    p_kjv: float
    words: list[str]  # cleaned words, in order
    known: list[bool]  # whether the model has a feature / vocabulary entry for the word
    p_kjv_without: np.ndarray  # P(KJV) with each word deleted
    influence: np.ndarray  # log-odds of KJV lost when the word is deleted (> 0: pushes toward KJV)
    truncated: bool  # text longer than the model reads

    @property
    def label(self) -> str:
        return "KJV" if self.p_kjv >= 0.5 else "WEB"

    @property
    def confidence(self) -> float:
        return max(self.p_kjv, 1 - self.p_kjv)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class AppModel:
    """Base class: subclasses implement ``p_kjv`` and ``is_known``."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.max_words: int | None = None

    # Shown in the interface
    @property
    def name(self) -> str:
        return self.spec["display"]["name"]

    @property
    def display(self) -> dict:
        return self.spec["display"]

    def p_kjv(self, cleaned: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def is_known(self, word: str) -> bool:
        raise NotImplementedError

    def log_odds(self, cleaned: Sequence[str]) -> np.ndarray:
        """log(P(KJV) / P(WEB)); subclasses compute it before squashing, so it doesn't saturate."""
        return _logit(np.asarray(self.p_kjv(cleaned), dtype=np.float64))

    def explain(self, text: str) -> Explanation:
        """Predict ``text`` and score each word by deleting it (leave-one-out)."""
        words = clean(text).split()
        n = len(words) if self.max_words is None else min(len(words), self.max_words)
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1 :]) for i in range(n)]
        z = self.log_odds(variants)
        p = 1 / (1 + np.exp(-z))
        return Explanation(
            p_kjv=float(p[0]),
            words=words[:n],
            known=[self.is_known(w) for w in words[:n]],
            p_kjv_without=p[1:],
            influence=z[0] - z[1:],
            truncated=n < len(words),
        )


# --------------------------------------------------------------------------- #
# Linear n-gram models
# --------------------------------------------------------------------------- #
class LinearNgramModel(AppModel):
    """Reproduces scikit-learn's word n-gram vectorizers followed by a linear model.

    Features: binary or raw counts (optionally ``1 + log(tf)``), times an
    optional IDF vector, optionally L2-normalised. Score: ``x @ coef + intercept``,
    turned into P(KJV) with ``sigmoid(score_scale * score)``.
    """

    def __init__(self, spec: dict, weights: dict[str, np.ndarray], vocab: list[str]):
        super().__init__(spec)
        f = spec["features"]
        self.token_re = re.compile(f["token_pattern"])
        self.lowercase = f.get("lowercase", True)
        self.ngram_range = tuple(f["ngram_range"])
        self.binary = f.get("binary", False)
        self.sublinear_tf = f.get("sublinear_tf", False)
        self.norm = f.get("norm")
        self.score_scale = float(spec.get("score_scale", 1.0))
        self.index = {g: i for i, g in enumerate(vocab)}
        self.coef = weights["coef"].astype(np.float64)
        self.intercept = float(weights["intercept"])
        self.idf = weights["idf"].astype(np.float64) if "idf" in weights else None

    def _ngrams(self, text: str) -> list[str]:
        toks = self.token_re.findall(text.lower() if self.lowercase else text)
        lo, hi = self.ngram_range
        return [" ".join(toks[i : i + n]) for n in range(lo, hi + 1) for i in range(len(toks) - n + 1)]

    def _score(self, text: str) -> float:
        counts: dict[int, int] = {}
        for g in self._ngrams(text):
            j = self.index.get(g)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        if not counts:
            return self.intercept
        idx = np.fromiter(counts.keys(), dtype=np.int64)
        x = np.fromiter(counts.values(), dtype=np.float64)
        if self.binary:
            x = np.ones_like(x)
        elif self.sublinear_tf:
            x = 1 + np.log(x)
        if self.idf is not None:
            x = x * self.idf[idx]
        if self.norm == "l2":
            x = x / np.sqrt((x**2).sum())
        return float(x @ self.coef[idx] + self.intercept)

    def log_odds(self, cleaned: Sequence[str]) -> np.ndarray:
        return np.array([self._score(t) for t in cleaned], dtype=np.float64) * self.score_scale

    def p_kjv(self, cleaned: Sequence[str]) -> np.ndarray:
        return 1 / (1 + np.exp(-self.log_odds(cleaned)))

    def is_known(self, word: str) -> bool:
        return word in self.index


# --------------------------------------------------------------------------- #
# Keras networks
# --------------------------------------------------------------------------- #
def _activation(name: str, x: np.ndarray) -> np.ndarray:
    if name in (None, "linear"):
        return x
    if name == "relu":
        return np.maximum(x, 0)
    if name == "sigmoid":
        return 1 / (1 + np.exp(-x))
    if name == "tanh":
        return np.tanh(x)
    if name == "softmax":
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    raise ValueError(f"Unsupported activation {name!r}")


def _conv1d(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray | None, padding: str) -> np.ndarray:
    k = kernel.shape[0]
    if padding == "same":  # TensorFlow puts the extra pad on the right
        left = (k - 1) // 2
        x = np.pad(x, ((0, 0), (left, k - 1 - left), (0, 0)))
    elif padding != "valid":
        raise ValueError(f"Unsupported Conv1D padding {padding!r}")
    win = np.lib.stride_tricks.sliding_window_view(x, k, axis=1)  # (n, L', d, k)
    win = win.transpose(0, 1, 3, 2).reshape(x.shape[0], -1, k * x.shape[2])
    out = win @ kernel.reshape(k * x.shape[2], -1)
    return out if bias is None else out + bias


class KerasGraphModel(AppModel):
    """Evaluates an exported Keras graph on vectorised text (Keras TextVectorization semantics)."""

    def __init__(self, spec: dict, weights: dict[str, np.ndarray], vocab: list[str]):
        super().__init__(spec)
        self.seq_length = int(spec["seq_length"])
        self.max_words = self.seq_length
        self.kjv = spec["classes"].index("KJV")
        self.index = {w: i for i, w in enumerate(vocab) if i > 1}  # 0 = padding, 1 = unknown
        self.layers = spec["layers"]
        self.w = {k: v.astype(np.float32) for k, v in weights.items()}

    def vectorize(self, cleaned: Sequence[str]) -> np.ndarray:
        ids = np.zeros((len(cleaned), self.seq_length), dtype=np.int64)
        for r, text in enumerate(cleaned):
            toks = text.split()[: self.seq_length]
            ids[r, : len(toks)] = [self.index.get(t, 1) for t in toks]
        return ids

    def forward(self, ids: np.ndarray, logits: bool = False) -> np.ndarray:
        """Run the graph; with ``logits`` the last layer's softmax is skipped (two-class output only)."""
        out: dict[str, np.ndarray] = {}
        last = self.layers[-1]["name"]
        for layer in self.layers:
            name, kind, cfg = layer["name"], layer["class_name"], layer["config"]
            xs = [out[i] for i in layer["inbound"]]
            w = lambda i: self.w.get(f"{name}/{i}")  # noqa: E731
            if kind == "InputLayer":
                y = ids
            elif kind == "Embedding":
                y = w(0)[xs[0]]
            elif kind == "GlobalAveragePooling1D":
                y = xs[0].mean(axis=1)
            elif kind == "GlobalMaxPooling1D":
                y = xs[0].max(axis=1)
            elif kind == "Conv1D":
                y = _activation(cfg.get("activation"), _conv1d(xs[0], w(0), w(1), cfg.get("padding", "valid")))
            elif kind == "Dense":
                y = xs[0] @ w(0)
                if cfg.get("use_bias", True):
                    y = y + w(1)
                if not (logits and name == last and cfg.get("activation") == "softmax"):
                    y = _activation(cfg.get("activation"), y)
            elif kind == "Activation":
                y = _activation(cfg["activation"], xs[0])
            elif kind == "Concatenate":
                y = np.concatenate(xs, axis=-1)
            elif kind in ("Dropout", "SpatialDropout1D"):
                y = xs[0]  # no-ops at inference
            else:
                raise ValueError(f"Layer type {kind!r} is not supported by the app runtime")
            out[name] = y
        return out[last]

    def _batched(self, cleaned: Sequence[str], logits: bool) -> np.ndarray:
        parts = [self.forward(self.vectorize(cleaned[i : i + 512]), logits) for i in range(0, len(cleaned), 512)]
        return np.concatenate(parts) if parts else np.zeros((0, len(self.spec["classes"])))

    def p_kjv(self, cleaned: Sequence[str]) -> np.ndarray:
        return self._batched(cleaned, logits=False)[:, self.kjv]

    def log_odds(self, cleaned: Sequence[str]) -> np.ndarray:
        last = self.layers[-1]
        if len(self.spec["classes"]) != 2 or last["class_name"] != "Dense" or last["config"].get("activation") != "softmax":
            return super().log_odds(cleaned)
        z = self._batched(cleaned, logits=True).astype(np.float64)
        return z[:, self.kjv] - z[:, 1 - self.kjv]

    def is_known(self, word: str) -> bool:
        return word in self.index


# --------------------------------------------------------------------------- #
def load_model(model_dir: Path | str) -> AppModel:
    model_dir = Path(model_dir)
    spec = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    with np.load(model_dir / spec["weights"]) as npz:
        weights = {k: npz[k] for k in npz.files}
    vocab = (model_dir / spec["vocab"]).read_text(encoding="utf-8").split("\n")
    kinds = {"linear_ngram": LinearNgramModel, "keras_graph": KerasGraphModel}
    return kinds[spec["type"]](spec, weights, vocab)
