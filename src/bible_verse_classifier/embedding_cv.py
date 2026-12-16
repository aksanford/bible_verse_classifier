"""Phase 2 runner: the ground-up network with learned vs pretrained embeddings.

Every run uses early stopping and the R folds, and appends to
``<out>/results.csv`` (one row per run, fold and seed) and ``<out>/oof/``, so
it can be stopped and restarted (as on Colab) without repeating work.

Run ids:
    P0          learned from scratch (the reference, same as B0 with early stopping)
    P1          GloVe 6B 300d
    P2          GloVe 840B 300d
    P3          fastText crawl-300d-2M-subword (subword vectors)
    P4          word2vec trained per fold on that fold's training verses + ASV + YLT
    P5          best of P1-P4 plus a learned 32-dimension embedding

P1-P4 each run frozen (suffix ``-frz``) and fine-tuned (``-ft``).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from . import config
from .baselines import has_archaic_marker
from .cv import iter_folds, oof_frame, run_keras_fold
from .pretrained import build_pretrained_model, embedding_matrix, train_bible_vectors

FIELDS = ["run", "fold", "seed", "val_acc", "undecided_acc", "coverage", "epochs_run", "best_epoch", "seconds"]


def done_runs(out_dir: Path | str) -> set[tuple[str, int, int]]:
    path = Path(out_dir) / "results.csv"
    if not path.exists():
        return set()
    prev = pd.read_csv(path)
    return set(zip(prev["run"], prev["fold"], prev["seed"]))


def _append(out_dir: Path, row: dict) -> None:
    path = out_dir / "results.csv"
    new_file = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def run_embedding_cv(
    pool: pd.DataFrame,
    out_dir: Path | str,
    run: str,
    vectors: Mapping[str, np.ndarray] | Callable[[pd.DataFrame], Mapping[str, np.ndarray]] | None,
    trainable: bool = True,
    learned_dim: int = 0,
    seeds: Iterable[int] = (62095, 122197),
    folds: Iterable[int] | None = None,
    params: Mapping = config.BEST_PARAMS,
    deadline: float | None = None,
) -> pd.DataFrame:
    """Cross-validate one embedding configuration; returns this call's new rows.

    ``vectors`` is a word -> vector mapping, or a function of the fold's
    training rows that returns one (run P4 trains vectors per fold), or
    ``None`` for learned embeddings (P0). ``deadline`` is a ``time.time()``
    value after which no new fold is started.
    """
    out_dir = Path(out_dir)
    (out_dir / "oof").mkdir(parents=True, exist_ok=True)
    done = done_runs(out_dir)
    rows = []
    for fold, train_part, val_part in iter_folds(pool):
        if folds is not None and fold not in set(folds):
            continue
        for seed in seeds:
            if (run, fold, seed) in done:
                continue
            if deadline is not None and time.time() > deadline:
                return pd.DataFrame(rows)
            t0 = time.time()
            coverage = {}
            build = None
            if vectors is not None:
                fold_vectors = vectors(train_part) if callable(vectors) else vectors

                def build(ds, fold_vectors=fold_vectors):
                    vocab = ds.vectorizer.get_vocabulary()
                    dim = len(next(iter(fold_vectors.values())))
                    matrix, coverage["value"] = embedding_matrix(vocab, fold_vectors, dim, seed=seed)
                    return build_pretrained_model(matrix, params, trainable=trainable, learned_dim=learned_dim)

            p_kjv, info = run_keras_fold(train_part, val_part, params=params, seed=seed, build=build)
            oof = oof_frame(val_part, p_kjv, run, fold, seed)
            oof.to_csv(out_dir / "oof" / f"{run}_seed{seed}_fold{fold}.csv.gz", index=False)
            correct = (oof["pred"] == oof["version"]).to_numpy()
            undecided = ~val_part["text"].map(has_archaic_marker).to_numpy()
            row = {
                "run": run,
                "fold": fold,
                "seed": seed,
                "val_acc": correct.mean(),
                "undecided_acc": correct[undecided].mean(),
                "coverage": round(coverage["value"], 4) if coverage else "",
                "epochs_run": info["epochs_run"],
                "best_epoch": info["best_epoch"],
                "seconds": round(time.time() - t0, 1),
            }
            _append(out_dir, row)
            rows.append(row)
            print(f"{run:>8} fold {fold} seed {seed}: val_acc {row['val_acc']:.4f} "
                  f"coverage {row['coverage'] or '-'} ({row['seconds']}s)", flush=True)
    return pd.DataFrame(rows)


def bible_vector_trainer(extra_texts: Iterable[str], method: str = "word2vec", dim: int = 300, seed: int = 62095):
    """Return a per-fold function for run P4: train vectors on fold-training text + ``extra_texts``.

    Uses only the fold's training verses (never its validation verses), so the
    vectors carry no information about the verses being scored. The early
    stopping hold-out is part of the training verses here; it holds no labels.
    """
    extra = list(extra_texts)

    def make(train_part: pd.DataFrame) -> Mapping[str, np.ndarray]:
        texts = list(train_part["text"].unique()) + extra
        kv = train_bible_vectors(texts, dim=dim, method=method, seed=seed)
        return {w: kv[w] for w in kv.index_to_key}

    return make

