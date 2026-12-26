"""Dependency-light model runtime for the app (NumPy only, so it runs under Pyodide).

``scripts/export_app_model.py`` writes a model as ``model.json`` (what kind of
model it is, how to show it, and its settings) plus a NumPy weights file. Two
kinds are supported, so the final model can be swapped in by re-exporting it:

* ``linear_ngram``: a linear classifier on word n-grams, such as NB-SVM or
  TF-IDF logistic regression (scikit-learn ``CountVectorizer`` /
  ``TfidfVectorizer`` features);
* ``keras_graph``: a Keras network built from Embedding, Conv1D, global
  pooling, Concatenate, Dense and Dropout layers (the original network and the
  phase 3/5 CNNs), evaluated layer by layer. It can have a phrase table next to
  it: one weight per version for every known word, pair, triple, ..., added to
  the network's logits before the softmax.

Every model takes cleaned text (see ``textclean.py``) and returns one
probability per version, in the order of ``classes`` in ``model.json``. Any
number of versions from two up works.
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
    """One prediction, and what each word contributes to it.

    ``influence`` is the predicted version's log-odds lost when the word is
    deleted: above 0 the word supports the prediction, below 0 it pulls away
    from it. ``toward`` is the version each word pulls to: the predicted one,
    or else the version that loses the most probability without the word.
    """

    classes: list[str]
    p: np.ndarray  # one probability per class
    words: list[str]  # cleaned words, in order
    known: list[bool]  # whether the model has a feature / vocabulary entry for the word
    p_without: np.ndarray  # (words, classes) probabilities with each word deleted
    influence: np.ndarray
    toward: list[str]
    truncated: bool  # text longer than the model reads

    @property
    def label(self) -> str:
        return self.classes[int(self.p.argmax())]

    @property
    def confidence(self) -> float:
        return float(self.p.max())


def _log_softmax(s: np.ndarray) -> np.ndarray:
    return s - np.logaddexp.reduce(s, axis=1, keepdims=True)


def _log_odds(s: np.ndarray, k: int) -> np.ndarray:
    return s[:, k] - np.logaddexp.reduce(np.delete(s, k, axis=1), axis=1)


class AppModel:
    """Base class: subclasses implement ``scores`` and ``is_known``."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.classes: list[str] = list(spec["classes"])
        self.max_words: int | None = None

    # Shown in the interface
    @property
    def name(self) -> str:
        return self.spec["display"]["name"]

    @property
    def display(self) -> dict:
        return self.spec["display"]

    def scores(self, cleaned: Sequence[str]) -> np.ndarray:
        """(texts, classes) scores whose softmax is the model's probabilities.

        Working before the softmax keeps ``log_odds`` from saturating.
        """
        raise NotImplementedError

    def is_known(self, word: str) -> bool:
        raise NotImplementedError

    def probs(self, cleaned: Sequence[str]) -> np.ndarray:
        """(texts, classes) probabilities."""
        return np.exp(_log_softmax(self.scores(cleaned)))

    def log_odds(self, cleaned: Sequence[str], k: int) -> np.ndarray:
        """log(P(class k) / P(any other class))."""
        return _log_odds(self.scores(cleaned), k)

    def explain(self, text: str, among: Sequence[str] | None = None) -> Explanation:
        """Predict ``text`` and score each word by deleting it (leave-one-out).

        ``among`` narrows the answer down to some of the versions.
        """
        classes = list(among or self.classes)
        words = clean(text).split()
        n = len(words) if self.max_words is None else min(len(words), self.max_words)
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1 :]) for i in range(n)]
        s = self.scores(variants)[:, [self.classes.index(c) for c in classes]]
        p = np.exp(_log_softmax(s))
        top = int(p[0].argmax())
        z = _log_odds(s, top)
        influence = z[0] - z[1:]
        gain = p[0] - p[1:]  # probability each version owes to the word
        gain[:, top] = -np.inf
        toward = [classes[top if infl >= 0 else int(g.argmax())] for infl, g in zip(influence, gain)]
        return Explanation(
            classes=classes,
            p=p[0],
            words=words[:n],
            known=[self.is_known(w) for w in words[:n]],
            p_without=p[1:],
            influence=influence,
            toward=toward,
            truncated=n < len(words),
        )


# --------------------------------------------------------------------------- #
# Linear n-gram models
# --------------------------------------------------------------------------- #
class LinearNgramModel(AppModel):
    """Reproduces scikit-learn's word n-gram vectorizers followed by a linear model.

    Features: binary or raw counts (optionally ``1 + log(tf)``), times an
    optional IDF vector, optionally L2-normalised. Decision values are
    ``score_scale * (x @ coef + intercept)``, turned into probabilities by ``link``:

    * ``sigmoid``: two classes, one decision value, in favour of the first class;
    * ``softmax``: one value per class (multinomial logistic regression);
    * ``ovr``: one value per class from separate one-vs-rest classifiers, whose
      sigmoids are rescaled to sum to 1 (as scikit-learn does).

    ``coef`` is ``(features,)`` for ``sigmoid`` and ``(features, classes)`` otherwise.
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
        self.link = spec.get("link", "sigmoid")
        if self.link not in ("sigmoid", "softmax", "ovr"):
            raise ValueError(f"Unsupported link {self.link!r}")
        self.index = {g: i for i, g in enumerate(vocab)}
        self.coef = weights["coef"].reshape(len(vocab), -1).astype(np.float64)
        self.intercept = weights["intercept"].reshape(-1).astype(np.float64)
        expected = 1 if self.link == "sigmoid" else len(self.classes)
        if self.coef.shape[1] != expected or (self.link == "sigmoid" and len(self.classes) != 2):
            raise ValueError(f"{self.link} model with {self.coef.shape[1]} outputs does not fit classes {self.classes}")
        self.idf = weights["idf"].astype(np.float64) if "idf" in weights else None

    def _ngrams(self, text: str) -> list[str]:
        toks = self.token_re.findall(text.lower() if self.lowercase else text)
        lo, hi = self.ngram_range
        return [" ".join(toks[i : i + n]) for n in range(lo, hi + 1) for i in range(len(toks) - n + 1)]

    def _decision(self, text: str) -> np.ndarray:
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
        return x @ self.coef[idx] + self.intercept

    def scores(self, cleaned: Sequence[str]) -> np.ndarray:
        z = np.array([self._decision(t) for t in cleaned]).reshape(len(cleaned), -1) * self.score_scale
        if self.link == "sigmoid":
            return np.hstack([z, np.zeros_like(z)])
        return -np.logaddexp(0, -z) if self.link == "ovr" else z  # ovr: log(sigmoid(z))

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

    def __init__(self, spec: dict, weights: dict[str, np.ndarray], vocab: list[str], phrases: Sequence[str] = ()):
        super().__init__(spec)
        weights = dict(weights)
        self.phrase_coef = weights.pop("phrases", None)
        self.phrase_index = {p: i for i, p in enumerate(phrases)}
        self.phrase_lengths = sorted({p.count(" ") + 1 for p in phrases})
        self.seq_length = int(spec["seq_length"])
        self.max_words = self.seq_length
        self.index = {w: i for i, w in enumerate(vocab) if i > 1}  # 0 = padding, 1 = unknown
        self.layers = spec["layers"]
        self.w = {k: v.astype(np.float32) for k, v in weights.items()}
        # Padding beyond the reach of the convolutions repeats the same values, so ``vectorize`` cuts it. Max
        # pooling doesn't notice, and average pooling adds the cut positions back.
        self.reach = sum(self.w[f"{l['name']}/0"].shape[0] for l in self.layers if l["class_name"] == "Conv1D")

    def vectorize(self, cleaned: Sequence[str]) -> np.ndarray:
        split = [text.split()[: self.seq_length] for text in cleaned]
        length = min(self.seq_length, max(map(len, split), default=0) + 2 * self.reach + 1)
        ids = np.zeros((len(split), length), dtype=np.int64)
        for r, toks in enumerate(split):
            ids[r, : len(toks)] = [self.index.get(t, 1) for t in toks]
        return ids

    def forward(self, ids: np.ndarray, logits: bool = False) -> np.ndarray:
        """Run the graph; with ``logits`` the last layer's softmax is skipped."""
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
                n, cut = xs[0].shape[1], self.seq_length - ids.shape[1]
                y = (xs[0].sum(axis=1) + cut * xs[0][:, n - 1 - self.reach]) / (n + cut) if cut else xs[0].mean(axis=1)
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

    def phrase_scores(self, cleaned: Sequence[str]) -> np.ndarray:
        """(texts, classes) sums of the weights of all known phrases in each text, counting repeats."""
        out = np.zeros((len(cleaned), len(self.classes)))
        for r, text in enumerate(cleaned):
            toks = text.split()[: self.seq_length]
            grams = (" ".join(toks[i : i + n]) for n in self.phrase_lengths for i in range(len(toks) - n + 1))
            found = [self.phrase_index[g] for g in grams if g in self.phrase_index]
            out[r] = self.phrase_coef[found].sum(axis=0, dtype=np.float64)
        return out

    def scores(self, cleaned: Sequence[str]) -> np.ndarray:
        """The logits, or log-probabilities if the last layer is something else than a softmax or linear Dense."""
        last = self.layers[-1]
        activation = last["config"].get("activation") if last["class_name"] == "Dense" else "other"
        softmax, logits = activation == "softmax", activation in ("softmax", "linear", None)
        parts = [self.forward(self.vectorize(cleaned[i : i + 512]), logits=softmax) for i in range(0, len(cleaned), 512)]
        out = np.concatenate(parts).astype(np.float64) if parts else np.zeros((0, len(self.classes)))
        if out.shape[1] != len(self.classes):
            raise ValueError(f"The network has {out.shape[1]} outputs but the model lists {len(self.classes)} classes")
        out = out if logits else np.log(np.clip(out, 1e-7, None))
        return out if self.phrase_coef is None else out + self.phrase_scores(cleaned)

    def is_known(self, word: str) -> bool:
        return word in self.index


# --------------------------------------------------------------------------- #
def load_model(model_dir: Path | str) -> AppModel:
    model_dir = Path(model_dir)
    spec = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    with np.load(model_dir / spec["weights"]) as npz:
        weights = {k: npz[k] for k in npz.files}
    vocab = (model_dir / spec["vocab"]).read_text(encoding="utf-8").split("\n")
    if spec["type"] == "linear_ngram":
        return LinearNgramModel(spec, weights, vocab)
    if spec["type"] != "keras_graph":
        raise ValueError(f"Unknown model type {spec['type']!r}")
    phrases = (model_dir / spec["phrases"]).read_text(encoding="utf-8").split("\n") if "phrases" in spec else ()
    return KerasGraphModel(spec, weights, vocab, phrases)
