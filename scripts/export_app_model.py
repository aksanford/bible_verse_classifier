"""Export a model, plus the verse table, for the Shiny app in ``app/``.

The app runs in the browser (Shinylive), so it can't use scikit-learn or
TensorFlow. This script writes the model in the app's own format
(``app/model/model.json`` + weights + vocabulary, read by ``app/models.py``),
checks that the app's NumPy runtime reproduces the original model on every
verse, and writes ``app/data/verses.csv.gz`` with each verse's display text
and the model's P(KJV).

While the test set is sealed (the default), test verses are listed with their
text only: nothing is scored on them. Pass ``--unseal-test`` only once the
final model has been evaluated. For train/validation verses the table also
holds held-out predictions (``p_cv``) from 5-fold cross-validation: fitted
here for NB-SVM, or read from the CV experiment's out-of-fold file (``--oof``)
for a Keras model.

Usage:
    # NB-SVM (linear model on word n-grams), fitted here on train + validation
    python scripts/export_app_model.py nbsvm --alpha 1 --C 4 --ngram-max 3 \\
        --metric "5-fold cross-validated accuracy" 0.9363

    # A Keras model saved by scripts/train_final_cnn.py or scripts/train.py (any
    # end-to-end model whose first layer is TextVectorization), here the final CNN
    python scripts/export_app_model.py --name "CNN" --status final --unseal-test \\
        --metric "test accuracy" 0.9381 --metric "5-fold cross-validated accuracy" 0.9338 \\
        keras models/final_cnn/final_cnn.keras --oof docs/results/cv/oof/cnn_28_*.csv.gz
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bible_verse_classifier import config
from bible_verse_classifier.cv import iter_folds, load_folds, cv_pool
from bible_verse_classifier.data import load_splits

APP_DIR = config.PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
from models import load_model  # noqa: E402
from textclean import clean, strip_markup  # noqa: E402

WEIGHTS, VOCAB = "weights.npz", "vocab.txt"


# --------------------------------------------------------------------------- #
# Model exporters: each writes model.json/weights/vocab and returns a function
# giving the *original* model's P(KJV) for cleaned texts, for the check.
# --------------------------------------------------------------------------- #
def fit_nbsvm(train: pd.DataFrame, alpha: float, C: float, ngram_max: int, min_df: int):
    """NB-SVM as in ``baselines.fit_predict_nbsvm``; returns (vectorizer, r, classifier, predict)."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = CountVectorizer(ngram_range=(1, ngram_max), min_df=min_df, binary=True)
    X = vec.fit_transform(train["text"])
    y = (train["version"] == "KJV").to_numpy(dtype=int)
    p = alpha + X[y == 1].sum(axis=0)
    q = alpha + X[y == 0].sum(axis=0)
    r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
    clf = LogisticRegression(C=C, max_iter=3000).fit(X.multiply(r).tocsr(), y)
    return vec, r, clf, lambda texts: clf.predict_proba(vec.transform(texts).multiply(r).tocsr())[:, 1]


def export_nbsvm(args, train: pd.DataFrame, out: Path, display: dict):
    settings = dict(alpha=args.alpha, C=args.C, ngram_max=args.ngram_max, min_df=args.min_df)
    vec, r, clf, predict = fit_nbsvm(train, **settings)
    vocab = vec.get_feature_names_out()
    # Binary features scaled by r and then weighted by coef == binary features weighted by r * coef.
    coef = (clf.coef_.ravel() * r).astype(np.float32)
    spec = {
        "type": "linear_ngram",
        "features": {
            "token_pattern": vec.token_pattern,
            "lowercase": True,
            "ngram_range": [1, args.ngram_max],
            "binary": True,
        },
        "score_scale": 1.0,
        "settings": settings,
    }
    np.savez_compressed(out / WEIGHTS, coef=coef, intercept=np.float64(clf.intercept_[0]))
    (out / VOCAB).write_text("\n".join(vocab), encoding="utf-8")
    display.setdefault("name", "NB-SVM")
    display.setdefault(
        "summary",
        f"A linear model on word 1–{args.ngram_max}-grams. Each n-gram is weighted by how much more often it "
        "appears in one translation than the other (its naive-Bayes log-count ratio), then a logistic "
        "regression combines them.",
    )
    return spec, predict


def _keras_layers(model) -> list[dict]:
    """Flatten a Sequential or functional Keras model into layers with named inputs."""
    from tensorflow import keras

    if isinstance(model, keras.Sequential):
        layers, prev = [], None
        for layer in model.layers:
            layers.append({"layer": layer, "inbound": [prev] if prev else ["input"]})
            prev = layer.name
        return [{"layer": None, "name": "input", "inbound": []}] + layers

    def history(obj, found):
        if isinstance(obj, dict):
            if "keras_history" in obj.get("config", {}):
                found.append(obj["config"]["keras_history"][0])
            for v in obj.values():
                history(v, found)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                history(v, found)
        return found

    cfg = {c["name"]: c for c in model.get_config()["layers"]}
    return [{"layer": model.get_layer(n), "inbound": history(c.get("inbound_nodes", []), [])} for n, c in cfg.items()]


def export_keras(args, train: pd.DataFrame, out: Path, display: dict):
    from tensorflow import keras

    full = keras.models.load_model(args.model, compile=False)
    vectorizer = next(l for l in full.layers if isinstance(l, keras.layers.TextVectorization))
    net = next(l for l in full.layers if isinstance(l, keras.Model))
    vcfg = vectorizer.get_config()
    if vcfg.get("ngrams") or vcfg.get("output_mode") != "int":
        raise SystemExit("Only word-level TextVectorization (output_mode='int', no ngrams) is supported")

    layers, weights = [], {}
    for item in _keras_layers(net):
        layer = item["layer"]
        if layer is None:
            layers.append({"name": "input", "class_name": "InputLayer", "config": {}, "inbound": []})
            continue
        lc = layer.get_config()
        if lc.get("mask_zero"):
            raise SystemExit(f"Layer {layer.name}: masked embeddings (RNNs) are not supported by the app runtime")
        layers.append(
            {
                "name": layer.name,
                "class_name": layer.__class__.__name__,
                "config": {k: lc[k] for k in ("activation", "padding", "use_bias", "axis") if k in lc},
                "inbound": item["inbound"],
            }
        )
        for i, w in enumerate(layer.get_weights()):
            weights[f"{layer.name}/{i}"] = w.astype(np.float32)

    metrics = Path(args.model).parent / "metrics.json"  # written by scripts/train.py
    classes = json.loads(metrics.read_text())["classes"] if metrics.exists() else ["KJV", "WEB"]
    spec = {"type": "keras_graph", "seq_length": vcfg["output_sequence_length"], "classes": classes, "layers": layers}
    np.savez_compressed(out / WEIGHTS, **weights)
    (out / VOCAB).write_text("\n".join(vectorizer.get_vocabulary()), encoding="utf-8")
    display.setdefault("name", "Neural network")
    display.setdefault("summary", "A neural network trained on the words of each verse.")
    kjv = classes.index("KJV")
    return spec, lambda texts: net.predict(vectorizer(np.asarray(texts, dtype=str)), batch_size=1024, verbose=0)[:, kjv]


# --------------------------------------------------------------------------- #
def display_texts(raw_dir: Path) -> pd.DataFrame:
    """Raw KJV/WEB text for display, with the same per-version fixes as r/bible_clean.qmd."""
    frames = []
    for version in ("KJV", "WEB"):
        df = pd.read_csv(raw_dir / f"t_{version.lower()}.csv").assign(version=version)
        df["display"] = df["t"].astype(str).map(strip_markup)
        if version == "WEB":  # WEB appends Romans 16:25-27 to 14:23, marked "(14:24)" to "(14:26)"
            rom = re.split(r"\s*\(14:2[4-6]\)\s*", df.loc[df["id"] == 45014023, "display"].iloc[0])
            for vid, part in zip((45014023, 45016025, 45016026, 45016027), rom):
                df.loc[df["id"] == vid, "display"] = part
        frames.append(df[["id", "version", "display"]])
    return pd.concat(frames, ignore_index=True)


def held_out_predictions(args, splits) -> pd.DataFrame | None:
    """``id, version, fold, p_cv`` for the train/val verses, or None if unavailable."""
    pool = cv_pool(splits, load_folds(args.data_dir))
    if args.kind == "nbsvm":
        parts = []
        for k, train_part, val_part in iter_folds(pool):
            *_, predict = fit_nbsvm(train_part, args.alpha, args.C, args.ngram_max, args.min_df)
            parts.append(val_part[["id", "version"]].assign(fold=k, p_cv=predict(list(val_part["text"]))))
        return pd.concat(parts, ignore_index=True)
    if args.oof is None:
        return None
    oof = pd.concat([pd.read_csv(f) for f in args.oof], ignore_index=True)
    if args.oof_run:
        oof = oof[oof["run"] == args.oof_run]
    oof = oof.groupby(["id", "version"], as_index=False).agg(fold=("fold", "first"), p_cv=("p_KJV", "mean"))
    return oof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=config.DATA_DIR / "raw")
    parser.add_argument("--out-dir", type=Path, default=APP_DIR)
    parser.add_argument("--name", help="model name shown in the app")
    parser.add_argument("--summary", help="one-paragraph description shown in the app")
    parser.add_argument("--metric", nargs=2, action="append", metavar=("LABEL", "VALUE"),
                        help='repeatable, e.g. --metric "test accuracy" 0.938; the first is shown in the header')
    parser.add_argument("--status", choices=["preview", "final"], default="preview")
    parser.add_argument("--unseal-test", action="store_true", help="include test verses (only after the final evaluation)")
    sub = parser.add_subparsers(dest="kind", required=True)
    nb = sub.add_parser("nbsvm", help="fit NB-SVM on train + validation and export it")
    nb.add_argument("--alpha", type=float, default=1.0)
    nb.add_argument("--C", type=float, default=4.0)
    nb.add_argument("--ngram-max", type=int, default=3)
    nb.add_argument("--min-df", type=int, default=2)
    ke = sub.add_parser("keras", help="export a saved end-to-end Keras model")
    ke.add_argument("model", type=Path)
    ke.add_argument("--oof", type=Path, nargs="+", help="out-of-fold prediction files from the CV experiment (cv.oof_frame format); several seeds are averaged")
    ke.add_argument("--oof-run", help="keep only this run from --oof")
    args = parser.parse_args()

    splits = load_splits(args.data_dir)
    fit_on = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    # Test verses are listed (so every verse can be looked up) but not scored while the test set is sealed.
    verses = pd.concat([splits[s].assign(split=s) for s in ("train", "val", "test")], ignore_index=True)
    scored = (verses["split"] != "test") | args.unseal_test

    model_dir = args.out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    for old in model_dir.iterdir():
        old.unlink()
    display = {k: v for k, v in {"name": args.name, "summary": args.summary}.items() if v}
    spec, original = (export_nbsvm if args.kind == "nbsvm" else export_keras)(args, fit_on, model_dir, display)
    spec.update(
        weights=WEIGHTS,
        vocab=VOCAB,
        display=display | {"status": args.status, "trained_on": "training + validation verses"},
        metrics=[{"label": label, "value": float(value)} for label, value in (args.metric or [])],
        test_sealed=not args.unseal_test,
    )
    (model_dir / "model.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # 1. Python cleaning of the raw text == R's cleaned text, for every verse shown.
    disp = display_texts(args.raw_dir)
    verses = verses.merge(disp, on=["id", "version"], how="left", validate="1:1")
    assert verses["display"].notna().all(), "verses missing from the raw files"
    mismatch = verses["display"].map(clean) != verses["text"]
    assert not mismatch.any(), f"{mismatch.sum()} verses clean differently in Python, e.g.\n{verses[mismatch].head()}"
    print(f"Python cleaning matches R on all {len(verses):,} verses")

    # 2. The app runtime == the original model.
    app_model = load_model(model_dir)
    p_app = app_model.p_kjv(list(verses.loc[scored, "text"]))
    p_orig = original(list(verses.loc[scored, "text"]))
    diff = np.abs(p_app - p_orig).max()
    assert diff < 1e-4, f"app runtime differs from the original model by {diff}"
    print(f"App runtime matches the original model (max |dP| = {diff:.1e})")

    verses.loc[scored, "p_kjv"] = np.round(p_app, 4)

    # 3. Held-out predictions: for each train/val verse, P(KJV) from the
    #    cross-validation model that did not see it.
    oof = held_out_predictions(args, splits)
    if oof is not None:
        verses = verses.merge(oof, on=["id", "version"], how="left", validate="1:1")
        pool = verses[verses["p_cv"].notna()]
        fold_acc = pool.assign(ok=(pool["p_cv"] > 0.5) == (pool["version"] == "KJV")).groupby("fold")["ok"].mean()
        print(f"Held-out (5-fold CV) accuracy: {fold_acc.mean():.4f} (folds {', '.join(f'{a:.4f}' for a in fold_acc)})")
        if not args.metric:
            spec["metrics"] = [{"label": "5-fold cross-validated accuracy", "value": float(fold_acc.mean())}]
            (model_dir / "model.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    else:
        verses["p_cv"], verses["fold"] = np.nan, np.nan
    verses["p_cv"] = verses["p_cv"].round(4)
    table = verses.rename(columns={"b": "book", "c": "chapter"})[
        ["id", "book", "chapter", "verse", "version", "split", "fold", "p_kjv", "p_cv", "display"]
    ].sort_values(["id", "version"])
    table["fold"] = table["fold"].astype("Int64")
    (args.out_dir / "data").mkdir(exist_ok=True)
    table.to_csv(args.out_dir / "data" / "verses.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    fit = table[table["split"] != "test"]
    acc = ((fit["p_kjv"] >= 0.5) == (fit["version"] == "KJV")).mean()
    sealed = "" if args.unseal_test else " (test verses listed without predictions)"
    print(f"Wrote {len(table):,} verses{sealed}; accuracy on the verses it was trained on {acc:.4f}")
    if args.unseal_test:
        t = table[table["split"] == "test"]
        print(f"Test accuracy of the exported model: {((t['p_kjv'] >= 0.5) == (t['version'] == 'KJV')).mean():.4f}")


if __name__ == "__main__":
    main()
