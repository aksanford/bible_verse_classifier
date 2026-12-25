"""Phase 6: does giving the model more than one verse improve the prediction?

Trains the seven-version phrase network (or the KJV/WEB CNN) on folds that hold
out whole chapters, once on single verses and once on single verses plus random
passages of 2 to 10 verses, and scores passages of 1 to 10 consecutive verses
from the held-out chapters. The test set is never scored.

For every run it writes, to ``--out``:

    <task>_<training>_fold<k>_verses.csv.gz    single-verse probabilities
    <task>_<training>_fold<k>_joined.csv.gz    probabilities for verses joined into one text

``scripts/passage_report.py`` turns these into the results tables. A run whose
files exist is skipped, so the same command resumes an interrupted search.

Usage:
    python scripts/passage_cv.py --task seven --workers 4
    python scripts/passage_cv.py --task kjv_web --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bible_verse_classifier import config
from bible_verse_classifier.passages import chapter_folds, chapter_split, join_verses, passage_starts
from bible_verse_classifier.versions_cv import PAD_MARGIN, VERSIONS, encode_texts, fit_network, load_version_pool, oof_rows, predict

SIZES = (2, 3, 5, 10)
TASKS = {
    # the network chosen for the seven-version site (docs/seven_versions.md, 3a95b84c)
    "seven": (VERSIONS, {
        "batch_size": 256, "decay_epochs": 12, "dense_units": 256, "dropout": 0.3, "embedding_dim": 256, "filters": 128,
        "kernels": "1-2-3-5", "label_smoothing": 0.05, "learning_rate": 0.0015, "phrase_dropout": 0.5, "phrase_init": 0.1,
        "phrase_min_count": 3, "phrases": 3, "skip": 1, "spatial_dropout": 0.4, "word_dropout": 0.3}),
    # the settings of the final KJV/WEB network (scripts/train_final_cnn.py), without its 10,000-word limit
    "kjv_web": (("KJV", "WEB"), {"batch_size": 32}),
}
TRAINING = {"verses": 0, "passages": 10}


def run(task: str, training: str, fold: int, args) -> None:
    versions, settings = TASKS[task]
    stem = args.out / f"{task}_{training}_fold{fold}"
    done = Path(f"{stem}_joined.csv.gz")
    if done.exists():
        return
    pool = chapter_folds(load_version_pool(args.data_dir, versions))
    train, val = chapter_split(pool, fold)
    model, vocab, info = fit_network(train, versions, {**settings, "passages": TRAINING[training]}, args.seed)
    X = encode_texts(val["text"].tolist(), vocab)
    oof_rows(val, predict(model, X, phrases=model.phrases), versions).to_csv(f"{stem}_verses.csv.gz", index=False)

    rows = passage_starts(val, max(SIZES))
    parts = []
    for size in SIZES:
        joined = np.pad(join_verses(X, list(rows[:, :size])), ((0, 0), (0, PAD_MARGIN)))
        prob = predict(model, joined, batch_size=128, phrases=model.phrases)
        first = val.iloc[rows[:, 0]][["id", "version", "fold"]].reset_index(drop=True)
        parts.append(first.assign(verses=size, **{f"p_{v}": prob[:, i].round(5) for i, v in enumerate(versions)}))
    pd.concat(parts).to_csv(done, index=False)
    row = {"task": task, "training": training, "fold": fold, "seed": args.seed, "n_passages": len(rows), **info}
    Path(f"{stem}.json").write_text(json.dumps(row))
    print(row, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--training", nargs="+", choices=TRAINING, default=list(TRAINING))
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=62095)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "passages")
    parser.add_argument("--workers", type=int, default=1, help="runs at once, one CPU thread each")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(t, f) for f in args.folds for t in args.training]
    if args.workers == 1:
        for training, fold in jobs:
            run(args.task, training, fold, args)
        return
    env = {**os.environ, "OMP_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1"}
    running, failed = [], 0
    while jobs or running:  # start the next run as soon as any one ends
        while jobs and len(running) < args.workers:
            training, fold = jobs.pop(0)
            running.append(subprocess.Popen(
                [sys.executable, __file__, "--task", args.task, "--training", training, "--folds", str(fold), "--seed", str(args.seed),
                 "--data-dir", str(args.data_dir), "--out", str(args.out)], env=env))
        time.sleep(1)
        failed += sum(r.poll() not in (None, 0) for r in running)
        running = [r for r in running if r.poll() is None]
    sys.exit(f"{failed} runs failed" if failed else 0)


if __name__ == "__main__":
    main()
