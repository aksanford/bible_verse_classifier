"""Phase 5: combine the tuned NB-SVM and the tuned CNN from their out-of-fold predictions.

No model is retrained: every verse in the 5 CV folds already has a P(KJV)
from each model, predicted by a model that never saw its fold. Combinations:

    nbsvm        tuned NB-SVM alone (L3tuned)
    cnn_<seed>   tuned CNN alone, one seed;  cnn_2seed: the two seeds averaged
    avg          mean of the NB-SVM and CNN probabilities (equal weight)
    logit_w      weighted mean of the two models' log-odds; the weight is chosen
                 on the other four folds and applied to the held-out one
    stack        logistic regression on the two log-odds, fitted on the other
                 four folds' predictions and applied to the held-out one

Each combination is scored once with a single CNN seed (fair to the single
models) and once with the 2-seed CNN average. Accuracy is the mean over the 5
folds; the rule-undecided subset is scored as elsewhere. The test set is not
used.

Usage:
    python scripts/ensemble_cv.py --nbsvm outputs/cv5nb/oof --cnn outputs/tune_cnn/oof
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from bible_verse_classifier import config
from bible_verse_classifier.baselines import has_archaic_marker
from bible_verse_classifier.cv import load_cv_data

SEEDS = (62095, 122197)
WEIGHTS = np.round(np.arange(0, 1.0001, 0.05), 2)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_oof(nbsvm_dir: Path, cnn_dir: Path, nbsvm_run: str, cnn_run: str) -> pd.DataFrame:
    keys = ["id", "version", "fold"]
    nb = pd.concat(pd.read_csv(f) for f in sorted(nbsvm_dir.glob(f"{nbsvm_run}_seed-1_fold*.csv.gz")))
    df = nb[keys + ["p_KJV"]].rename(columns={"p_KJV": "nbsvm"})
    for seed in SEEDS:
        cnn = pd.concat(pd.read_csv(f) for f in sorted(cnn_dir.glob(f"{cnn_run}_seed{seed}_fold*.csv.gz")))
        df = df.merge(cnn[keys + ["p_KJV"]].rename(columns={"p_KJV": f"cnn_{seed}"}), on=keys, validate="1:1")
    df["cnn_2seed"] = df[[f"cnn_{s}" for s in SEEDS]].mean(axis=1)
    df["y"] = (df["version"] == "KJV").astype(int)
    return df


def fold_scores(df: pd.DataFrame, p: np.ndarray) -> pd.Series:
    correct = (p > 0.5) == df["y"].to_numpy().astype(bool)
    return pd.Series(correct).groupby(df["fold"].to_numpy()).mean()


def combine(df: pd.DataFrame, cnn_col: str) -> dict[str, np.ndarray]:
    nb, cnn = df["nbsvm"].to_numpy(), df[cnn_col].to_numpy()
    out = {"nbsvm": nb, "cnn": cnn, "avg": (nb + cnn) / 2}
    ln, lc = logit(nb), logit(cnn)
    folds = df["fold"].to_numpy()
    y = df["y"].to_numpy()
    logit_w, stack, chosen = np.zeros(len(df)), np.zeros(len(df)), {}
    for k in np.unique(folds):
        inner = folds != k
        accs = [(((w * ln[inner] + (1 - w) * lc[inner]) > 0) == y[inner]).mean() for w in WEIGHTS]
        w = WEIGHTS[int(np.argmax(accs))]
        chosen[int(k)] = float(w)
        logit_w[~inner] = 1 / (1 + np.exp(-(w * ln[~inner] + (1 - w) * lc[~inner])))
        X = np.column_stack([ln, lc])
        clf = LogisticRegression().fit(X[inner], y[inner])
        stack[~inner] = clf.predict_proba(X[~inner])[:, 1]
    out["logit_w"], out["stack"] = logit_w, stack
    out["_weights"] = chosen
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--nbsvm", type=Path, default=config.PROJECT_ROOT / "outputs" / "cv5nb" / "oof")
    parser.add_argument("--cnn", type=Path, default=config.PROJECT_ROOT / "outputs" / "tune_cnn" / "oof")
    parser.add_argument("--nbsvm-run", default="L3tuned")
    parser.add_argument("--cnn-run", default="cnn_28")
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "ensemble")
    args = parser.parse_args()

    pool, _ = load_cv_data(args.data_dir)
    undecided = pool.assign(undecided=~pool["text"].map(has_archaic_marker))[["id", "version", "undecided"]]
    df = load_oof(args.nbsvm, args.cnn, args.nbsvm_run, args.cnn_run).merge(undecided, on=["id", "version"])
    assert len(df) == len(pool), "OOF predictions must cover every pool row exactly once"

    rows = []
    for cnn_col in [f"cnn_{s}" for s in SEEDS] + ["cnn_2seed"]:
        preds = combine(df, cnn_col)
        weights = preds.pop("_weights")
        for method, p in preds.items():
            if method == "nbsvm" and cnn_col != f"cnn_{SEEDS[0]}":
                continue  # the NB-SVM does not depend on the CNN seed
            scores = fold_scores(df, p)
            und = df["undecided"].to_numpy()
            correct = (p > 0.5) == df["y"].to_numpy().astype(bool)
            rows.append({
                "method": method, "cnn": "-" if method == "nbsvm" else cnn_col,
                "val_acc": scores.mean(), "sd": scores.std(),
                "undecided_acc": pd.Series(correct[und]).groupby(df["fold"].to_numpy()[und]).mean().mean(),
                **{f"fold{k}": v for k, v in scores.items()},
                "nb_weight": "" if method != "logit_w" else ",".join(f"{weights[k]:.2f}" for k in sorted(weights)),
            })

    res = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / "ensemble_results.csv", index=False)
    print(res.drop(columns=[c for c in res if c.startswith("fold")]).round(4).to_string(index=False))

    nb_ok = (df["nbsvm"] > 0.5) == df["y"].astype(bool)
    cnn_ok = (df["cnn_2seed"] > 0.5) == df["y"].astype(bool)
    print(f"\ndisagree on {(nb_ok != cnn_ok).mean():.2%} of verses; "
          f"NB-SVM right there {(nb_ok & ~cnn_ok).sum()}, CNN right {(~nb_ok & cnn_ok).sum()}; "
          f"both wrong {(~nb_ok & ~cnn_ok).mean():.2%}")
    print(f"prediction correlation (log-odds): {np.corrcoef(logit(df['nbsvm']), logit(df['cnn_2seed']))[0, 1]:.3f}")


if __name__ == "__main__":
    main()
