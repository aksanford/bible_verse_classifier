"""Phase 5: tune the NB-SVM (L3) on the same 5 R folds as every other run.

Grid: word n-gram range 1..{2,3,4}, min document frequency {1,2}, naive-Bayes
smoothing alpha {0.5,1}, optional character 2-5 grams, and logistic-regression
C {1,2,4,8,16,32}. Features are built once per (fold, feature setting) and
every C is fitted on them. Each (fold, setting) job appends its rows to
``results.csv``, so an interrupted run resumes.

The NB-SVM is deterministic, so there are no seeds. Picking the best of 144
settings on the same folds that score it is optimistic, so the summary also
reports a leave-one-fold-out selection: for each fold, the setting is chosen
on the other four folds only and then scored on the held-out one. The test set
is never touched.

Usage:
    python scripts/tune_nbsvm.py --jobs 4
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from bible_verse_classifier import config
from bible_verse_classifier.baselines import has_archaic_marker, nbsvm_features
from bible_verse_classifier.cv import freeze_test_ids, iter_folds, load_cv_data

GRID = {
    "ngram_max": [2, 3, 4],
    "min_df": [1, 2],
    "alpha": [0.5, 1.0],
    "char": [False, True],
}
CS = [1, 2, 4, 8, 16, 32]


def feature_settings():
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        yield dict(zip(keys, values))


def run_job(fold: int, train_part: pd.DataFrame, val_part: pd.DataFrame, setting: dict) -> list[dict]:
    t0 = time.time()
    y = (train_part["version"] == "KJV").to_numpy(dtype=int)
    transform, X = nbsvm_features(
        train_part["text"], y, setting["ngram_max"], setting["min_df"], setting["alpha"],
        (2, 5) if setting["char"] else None,
    )
    Xv = transform(val_part["text"])
    truth = (val_part["version"] == "KJV").to_numpy()
    undecided = val_part["undecided"].to_numpy()
    rows = []
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=3000).fit(X, y)
        correct = (clf.predict_proba(Xv)[:, 1] > 0.5) == truth
        rows.append({**setting, "C": C, "fold": fold, "val_acc": correct.mean(),
                     "undecided_acc": correct[undecided].mean(), "n_features": X.shape[1],
                     "seconds": round(time.time() - t0, 1)})
    return rows


def summarise(res: pd.DataFrame) -> None:
    keys = list(GRID) + ["C"]
    res = res.assign(config=res[keys].astype(str).agg("|".join, axis=1))
    by_cfg = res.groupby("config").agg(val_acc=("val_acc", "mean"), sd=("val_acc", "std"),
                                       undecided_acc=("undecided_acc", "mean"), folds=("fold", "nunique"))
    by_cfg = by_cfg[by_cfg["folds"] == 5].sort_values("val_acc", ascending=False)
    print("top settings (mean over 5 folds):")
    print(by_cfg.head(10).round(4).to_string())
    wide = res.pivot_table(index="config", columns="fold", values="val_acc")
    wide = wide.loc[by_cfg.index]
    picks = []
    for k in wide.columns:
        chosen = wide.drop(columns=k).mean(axis=1).idxmax()
        picks.append({"fold": k, "chosen": chosen, "val_acc": wide.loc[chosen, k]})
    picks = pd.DataFrame(picks)
    print("\nleave-one-fold-out selection:")
    print(picks.to_string(index=False))
    print(f"honest tuned estimate: {picks['val_acc'].mean():.4f} (SD {picks['val_acc'].std():.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "tune_nbsvm")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    pool, test = load_cv_data(args.data_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"test set: {test['id'].nunique()} verses, sha256 {freeze_test_ids(test, args.out)[:12]}")
    pool["undecided"] = ~pool["text"].map(has_archaic_marker)

    results = args.out / "results.csv"
    done = set()
    if results.exists():
        prev = pd.read_csv(results)
        done = {(int(r.fold), tuple(str(getattr(r, k)) for k in GRID)) for r in prev.itertuples()}
    jobs = [
        (fold, tr, va, s)
        for fold, tr, va in iter_folds(pool)
        for s in feature_settings()
        if (fold, tuple(str(v) for v in s.values())) not in done
    ]
    print(f"{len(jobs)} (fold, setting) jobs to run")
    for rows in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(delayed(run_job)(*j) for j in jobs):
        df = pd.DataFrame(rows)
        df.to_csv(results, mode="a", header=not results.exists(), index=False)
        best = df.loc[df["val_acc"].idxmax()]
        print(f"fold {best['fold']} {dict((k, best[k]) for k in GRID)}: best C {best['C']} -> {best['val_acc']:.4f}", flush=True)

    summarise(pd.read_csv(results))


if __name__ == "__main__":
    main()
