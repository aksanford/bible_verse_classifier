"""Phase 6 tables: accuracy against the number of verses given.

Works only from saved held-out predictions, so nothing is trained here:

* ``pooling``: the single-verse predictions of the chosen networks (random-verse
  folds) combined over 1 to 20 consecutive verses, by four fixed rules and a learned one;
* ``training``: the runs of ``scripts/passage_cv.py`` (whole chapters held out),
  comparing pooled verses with verses joined into one text. ``vs_pooled`` is the
  gain over pooling the network trained on single verses, with the same correction.

Within each table all lengths start from the same verses: a passage of 3 is the
first 3 verses of the passage of 10. Intervals (95 %) resample whole chapters.

Usage:
    python scripts/passage_report.py pooling --task seven --oof <folder>/3a95b84c_seed62095_fold*.csv.gz
    python scripts/passage_report.py pooling --task kjv_web --oof docs/results/cv/oof/cnn_28_seed62095_fold*.csv.gz
    python scripts/passage_report.py training --task seven
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from bible_verse_classifier import config
from bible_verse_classifier.passages import RULES, chapter_key, passage_starts, pool_predictions
from bible_verse_classifier.versions_cv import VERSIONS, load_version_pool

SIZES = (1, 2, 3, 5, 10)
TASKS = {"seven": VERSIONS, "kjv_web": ("KJV", "WEB")}
BOOT = 1000


def read_predictions(files, versions) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "p_WEB" not in df:
        df["p_WEB"] = 1 - df["p_KJV"]
    df["book"], df["chapter"] = df["id"] // 1_000_000, df["id"] // 1000 % 1000
    return df


def interval(values: np.ndarray, chapters: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95 % interval of the mean of ``values``, resampling chapters."""
    _, code = np.unique(chapters, return_inverse=True)
    total, count = np.bincount(code, values), np.bincount(code)
    draws = np.random.default_rng(seed).multinomial(len(count), np.full(len(count), 1 / len(count)), size=BOOT)
    return tuple(np.quantile(draws @ total / (draws @ count), [0.025, 0.975]))


def calibration_error(confidence: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return sum(abs(confidence[which == b].sum() - hit[which == b].sum()) for b in range(bins)) / len(hit)


def ceiling(texts: np.ndarray, rows: np.ndarray) -> float:
    """Best accuracy possible on these passages: identical passages of different versions cannot be told apart."""
    return len({" | ".join(texts[r]) for r in rows}) / len(rows)


def learned_pooling(prob: np.ndarray, truth: np.ndarray, chapters: np.ndarray, folds: int = 5) -> np.ndarray:
    """Logistic regression on the summed log-probabilities of a passage, fitted on the passages of other chapters.

    ``prob`` is ``(passages, verses, classes)``. It learns which versions the
    network favours by mistake, an error that otherwise adds up verse by verse.
    """
    logs = np.log(np.clip(prob, 1e-5, 1)).sum(axis=1)
    logs -= logs.mean(axis=1, keepdims=True)
    out = np.zeros_like(logs)
    for fit, held in GroupKFold(folds).split(logs, truth, chapters):
        scale = logs[fit].std()
        out[held] = LogisticRegression(max_iter=1000).fit(logs[fit] / scale, truth[fit]).predict_proba(logs[held] / scale)
    return out


def pooling(args, versions) -> pd.DataFrame:
    pool = load_version_pool(args.data_dir, versions)
    df = read_predictions(args.oof, versions).merge(pool[["id", "version", "text"]], on=["id", "version"], validate="1:1")
    texts = df["text"].to_numpy()
    prob = df[[f"p_{v}" for v in versions]].to_numpy()
    truth, chapters = pd.Categorical(df["version"], categories=versions).codes, chapter_key(df)
    out = []
    for longest, sizes in ((10, SIZES), (20, (1, 10, 20))):
        rows = passage_starts(df, longest)
        for size in sizes:
            part = rows[:, :size]
            y, where = truth[part[:, 0]], chapters[part[:, 0]]
            for rule in (*RULES, "learned") if size > 1 else ("product", "learned"):
                P = learned_pooling(prob[part], y, where) if rule == "learned" else pool_predictions(prob[part], rule)
                hit = P.argmax(1) == y
                low, high = interval(hit, where)
                row = {"passages_from": longest, "verses": size, "rule": rule, "n": len(part), "acc": hit.mean(), "low": low, "high": high}
                if rule in ("product", "learned"):
                    row |= {"confidence": P.max(1).mean(), "calibration_error": calibration_error(P.max(1), hit), "ceiling": ceiling(texts, part)}
                    row |= {f"recall_{v}": hit[y == i].mean() for i, v in enumerate(versions)}
                out.append(row)
    # the same number of verses drawn from anywhere in the version: is a neighbour worth less than a random verse?
    rows, rng = passage_starts(df, 10), np.random.default_rng(0)
    by_version = {v: np.flatnonzero(truth == v) for v in range(len(versions))}
    for size in SIZES[1:]:
        y = truth[rows[:, 0]]
        part = np.stack([rng.choice(by_version[v], size) for v in y])
        out.append({"passages_from": 10, "verses": size, "rule": "product, random verses", "n": len(y), "acc": (pool_predictions(prob[part]).argmax(1) == y).mean()})
    return pd.DataFrame(out)


def training(args, versions) -> pd.DataFrame:
    cols, correct, frames = [f"p_{v}" for v in versions], {}, []
    for regime in ("verses", "passages"):
        files = sorted(args.runs.glob(f"{args.task}_{regime}_fold*_verses.csv.gz"))
        df = read_predictions(files, versions)
        rows = passage_starts(df, 10)
        first = df.iloc[rows[:, 0]]
        y, where = pd.Categorical(first["version"], categories=versions).codes, chapter_key(first)
        joined = pd.concat([pd.read_csv(str(f).replace("_verses.csv", "_joined.csv")) for f in files])
        for size in SIZES:
            single = df[cols].to_numpy()[rows[:, :size]]
            scores = {"pooled": pool_predictions(single), "pooled, learned": learned_pooling(single, y, where)}
            if size > 1:
                part = joined[joined["verses"] == size].set_index(["id", "version"])[cols]
                scores["joined"] = part.loc[list(zip(first["id"], first["version"]))].to_numpy()
                scores["joined, learned"] = learned_pooling(scores["joined"][:, None], y, where)
            for how, P in scores.items():
                hit = (P.argmax(1) == y).astype(float)
                correct[regime, how, size] = hit
                low, high = interval(hit, where)
                diff = hit - correct["verses", how if how.startswith("pooled") else how.replace("joined", "pooled"), size]
                dlow, dhigh = interval(diff, where)
                by_fold = pd.Series(diff).groupby(first["fold"].to_numpy()).mean()
                frames.append({"trained_on": regime, "given": how, "verses": size, "n": len(y), "acc": hit.mean(), "low": low, "high": high,
                               "vs_pooled": diff.mean(), "vs_low": dlow, "vs_high": dhigh, "folds_better": int((by_fold > 0).sum()), "folds": len(by_fold),
                               "calibration_error": calibration_error(P.max(1), hit), **{f"recall_{v}": hit[y == i].mean() for i, v in enumerate(versions)}})
    return pd.DataFrame(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", choices=["pooling", "training"])
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--oof", type=Path, nargs="+", help="held-out predictions, one file per fold (pooling)")
    parser.add_argument("--runs", type=Path, default=config.PROJECT_ROOT / "outputs" / "passages")
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "docs" / "results" / "cv")
    args = parser.parse_args()
    table = (pooling if args.table == "pooling" else training)(args, TASKS[args.task]).round(4)
    path = args.out / f"phase6_{args.table}_{args.task}.csv"
    table.to_csv(path, index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
