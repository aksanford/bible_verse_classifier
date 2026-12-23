"""Linear baseline for the seven-version task, on the same folds and rows as the CNN.

One classifier per version against the rest: binary word n-grams (and,
optionally, character n-grams) scaled by their naive-Bayes log-count ratio,
then logistic regression, as in ``baselines.fit_predict_nbsvm``. The seven
probabilities are rescaled to sum to 1.

Usage:
    python scripts/versions_linear.py --folds 1 --C 1 4
    python scripts/versions_linear.py --char 2 5 --C 1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from bible_verse_classifier import config
from bible_verse_classifier.versions_cv import VERSIONS, load_version_pool, oof_rows, score, training_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "versions_linear")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--C", type=float, nargs="+", default=[1.0])
    parser.add_argument("--ngram-max", type=int, default=3)
    parser.add_argument("--char", type=int, nargs=2, help="add character n-grams of these lengths")
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    (args.out / "oof").mkdir(parents=True, exist_ok=True)

    from scipy.sparse import hstack

    pool = load_version_pool(args.data_dir)
    for fold in args.folds:
        t0 = time.time()
        train = training_rows(pool[pool["fold"] != fold])
        val = pool[pool["fold"] == fold].reset_index(drop=True)
        vecs = [CountVectorizer(ngram_range=(1, args.ngram_max), min_df=2, binary=True, token_pattern=r"\S+", dtype=np.float32)]
        if args.char:
            vecs.append(CountVectorizer(analyzer="char_wb", ngram_range=tuple(args.char), min_df=2, binary=True, dtype=np.float32))
        X = hstack([v.fit_transform(train["text"]) for v in vecs]).tocsr()
        Xv = hstack([v.transform(val["text"]) for v in vecs]).tocsr()
        prob = {C: np.empty((len(val), len(VERSIONS))) for C in args.C}
        for j, version in enumerate(VERSIONS):
            y = (train["version"] == version).to_numpy()
            p, q = args.alpha + X[y].sum(axis=0), args.alpha + X[~y].sum(axis=0)
            r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
            Xr, Xvr = X.multiply(r).tocsr(), Xv.multiply(r).tocsr()
            for C in args.C:
                clf = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=200).fit(Xr, y)
                prob[C][:, j] = clf.predict_proba(Xvr)[:, 1]
        for C, P in prob.items():
            P = P / P.sum(axis=1, keepdims=True)
            name = f"w{args.ngram_max}{'_c%d-%d' % tuple(args.char) if args.char else ''}_C{C:g}"
            oof_rows(val, P, VERSIONS).to_csv(args.out / "oof" / f"{name}_fold{fold}.csv.gz", index=False)
            row = {"run": name, "fold": fold, **score(val, P, VERSIONS), "n_features": X.shape[1], "seconds": round(time.time() - t0, 1)}
            path = args.out / "results.csv"
            pd.DataFrame([row]).round(5).to_csv(path, mode="a", header=not path.exists(), index=False)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
