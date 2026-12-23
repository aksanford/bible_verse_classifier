"""Tune the CNN that tells apart seven Bible versions (or any others in all_versions.csv).

Every run trains one configuration on one fold with one seed, appends a row to
``results.csv`` and saves its out-of-fold predictions, so an interrupted
search resumes with the same command. Training uses only wording found in a
single version; scores are given for those rows and for all rows. The test set
is never loaded into the pool.

    # Search: configurations scored on fold 1 (Optuna TPE, or plain random without Optuna)
    python scripts/tune_versions_cnn.py search --trials 60 --workers 4
    python scripts/tune_versions_cnn.py search --trials 60 --workers 3 --sampler random --sampler-seed 7

    # Score chosen configurations on all folds: the K best of the search, or a JSON file {"name": {...}}
    python scripts/tune_versions_cnn.py folds --top 6 --workers 4
    python scripts/tune_versions_cnn.py folds --configs configs.json --seeds 62095 122197
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import random
import threading
import time
from pathlib import Path

import pandas as pd

from bible_verse_classifier import config
from bible_verse_classifier.versions_cv import DEFAULTS, VERSIONS

# Narrowed after a first round of single comparisons on fold 1: without word dropout every network
# overfitted by epoch 3, average pooling alone was weak, and wider embeddings needed more dropout.
SPACE = {
    "embedding_dim": [128, 256, 384],
    "filters": [128, 256],
    "kernels": ["1-2-3", "2-3", "1-2", "1-2-3-4", "1-2-3-5"],
    "pooling": ["max", "both"],
    "skip": [0, 1],
    "dense_units": [64, 128, 256],
    "dropout": [0.3, 0.4, 0.5, 0.6, 0.7],
    "spatial_dropout": [0.2, 0.3, 0.4, 0.5],
    "word_dropout": [0.1, 0.2, 0.3, 0.4],
    "learning_rate": (5e-4, 4e-3),
    "batch_size": [64, 128, 256],
    "by_verse": [0, 1],
    "min_count": [1, 2],
    "label_smoothing": [0.0, 0.05],
    "decay_epochs": [6, 8, 10, 12],
}


ADDED_LATER = ("ema", "phrases", "phrase_min_count", "phrase_init", "phrase_dropout")


def config_id(p: dict) -> str:
    """Short hash of a full configuration. Settings added after the first search count only when used."""
    p = {k: v for k, v in {**DEFAULTS, **p}.items() if k not in ADDED_LATER or v != DEFAULTS[k]}
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8]


class Runner:
    """Runs (configuration, fold, seed) jobs and remembers finished ones in ``results.csv``."""

    def __init__(self, data_dir: Path, out: Path):
        from bible_verse_classifier.versions_cv import load_version_pool

        self.pool, self.out, self.results = load_version_pool(data_dir), out, out / "results.csv"
        (out / "oof").mkdir(parents=True, exist_ok=True)

    def __call__(self, p: dict, fold: int, seed: int) -> float:
        from bible_verse_classifier.versions_cv import encode_texts, fit_network, oof_rows, predict, score

        p = {**DEFAULTS, **p}
        cid = config_id(p)
        done = finished(self.out)
        hit = done[(done["config"] == cid) & (done["fold"] == fold) & (done["seed"] == seed)]
        if len(hit):
            return float(hit["acc_unique"].iloc[0])
        val = self.pool[self.pool["fold"] == fold].reset_index(drop=True)
        model, vocab, info = fit_network(self.pool[self.pool["fold"] != fold], VERSIONS, p, seed)
        prob = predict(model, encode_texts(val["text"].tolist(), vocab), phrases=model.phrases)
        oof_rows(val, prob, VERSIONS).to_csv(self.out / "oof" / f"{cid}_seed{seed}_fold{fold}.csv.gz", index=False)
        row = {"config": cid, "fold": fold, "seed": seed, **score(val, prob, VERSIONS), **info,
               "settings": json.dumps(p, sort_keys=True)}
        row = {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
        append(self.results, row)
        print(f"{time.strftime('%H:%M')} {cid} fold {fold} seed {seed}: unique {row['acc_unique']:.4f} "
              f"all {row['acc_all']:.4f} ({info['seconds']}s, best epoch {info['best_epoch']}) {row['settings']}", flush=True)
        return row["acc_unique"]


def finished(out: Path) -> pd.DataFrame:
    path = out / "results.csv"
    return pd.read_csv(path, dtype={"config": str}) if path.exists() else pd.DataFrame(columns=["config", "fold", "seed", "acc_unique"])


def append(path: Path, row: dict) -> None:
    """Append one row; a lock file keeps parallel workers from interleaving."""
    lock = path.with_suffix(".lock")
    for _ in range(600):
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):
            time.sleep(0.1)
    try:
        new = not path.exists()
        with path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
    finally:
        lock.unlink(missing_ok=True)


def stay_awake() -> None:
    """On Windows, ask the system not to idle-sleep while this process runs (undone when it exits)."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def limit_threads(n: int) -> None:
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(1)


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #
def fold_worker(jobs: mp.Queue, args: argparse.Namespace) -> None:
    limit_threads(args.threads)
    run = Runner(args.data_dir, args.out)
    while (job := jobs.get()) is not None:
        run(*job)


def search_worker(number: int, args: argparse.Namespace) -> None:
    limit_threads(args.threads)
    run = Runner(args.data_dir, args.out)
    if args.sampler == "random":
        for i in range(number, args.trials, args.workers):
            rng = random.Random(f"{args.sampler_seed}-{i}")
            lo, hi = SPACE["learning_rate"]
            p = {k: (round(lo * (hi / lo) ** rng.random(), 6) if k == "learning_rate" else rng.choice(v)) for k, v in SPACE.items()}
            run(p, args.fold, config.BEST_SEED)
        return

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = open_study(args, number)

    def objective(trial):
        p = {k: (trial.suggest_float(k, *v, log=True) if k == "learning_rate" else trial.suggest_categorical(k, v)) for k, v in SPACE.items()}
        return run(p, args.fold, config.BEST_SEED)

    def stop_when_done(study, _):
        states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.RUNNING)
        if len(study.get_trials(deepcopy=False, states=states)) >= args.trials:
            study.stop()

    study.optimize(objective, n_trials=args.trials, callbacks=[stop_when_done])


def open_study(args: argparse.Namespace, number: int = 0):
    import optuna

    return optuna.create_study(
        study_name="versions_cnn", storage=f"sqlite:///{args.out / 'optuna.db'}", load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed + number, n_startup_trials=16, multivariate=True, constant_liar=True),
    )


def prepare_study(args: argparse.Namespace) -> None:
    """Close trials left running by an interrupted search and learn from runs made elsewhere (``--import``)."""
    import optuna

    study = open_study(args)
    for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING]):
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    if not args.imports:
        return
    dists = {k: optuna.distributions.FloatDistribution(*v, log=True) if k == "learning_rate" else optuna.distributions.CategoricalDistribution(v) for k, v in SPACE.items()}
    known = {json.dumps(t.params, sort_keys=True) for t in study.trials}
    for path in args.imports:
        for r in pd.read_csv(path).query("fold == @args.fold").itertuples():
            p = {k: json.loads(r.settings)[k] for k in SPACE}
            inside = all(SPACE[k][0] <= v <= SPACE[k][1] if k == "learning_rate" else v in SPACE[k] for k, v in p.items())
            if inside and json.dumps(p, sort_keys=True) not in known:
                study.add_trial(optuna.trial.create_trial(params=p, distributions=dists, value=r.acc_unique))


def follow_parent(target, *args) -> None:
    """Run a worker that exits if the main process is stopped, instead of training on unnoticed."""
    def watch():
        mp.parent_process().join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
    target(*args)


def start(target, arg_lists) -> None:
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=follow_parent, args=(target, *a)) for a in arg_lists]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    if any(proc.exitcode for proc in procs):
        raise SystemExit(f"worker exit codes: {[proc.exitcode for proc in procs]}")


def summary(out: Path, top: int = 12) -> pd.DataFrame:
    df = finished(out)
    if df.empty:
        return df
    table = df.groupby("config").agg(
        folds=("fold", "nunique"), runs=("fold", "size"), acc_unique=("acc_unique", "mean"), macro=("macro", "mean"),
        acc_all=("acc_all", "mean"), any_match=("any_match", "mean"), logloss=("logloss", "mean"),
        seconds=("seconds", "mean"), settings=("settings", "first"),
    ).sort_values(["folds", "acc_unique"], ascending=False)
    print(table.head(top).round(4).to_string())
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["search", "folds", "summary"])
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "versions_cnn")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1, help="TensorFlow threads per worker")
    parser.add_argument("--fold", type=int, default=1, help="search: the fold that scores each configuration")
    parser.add_argument("--trials", type=int, default=60, help="search: total configurations wanted")
    parser.add_argument("--sampler", choices=["tpe", "random"], default="tpe")
    parser.add_argument("--sampler-seed", type=int, default=2412)
    parser.add_argument("--import", dest="imports", type=Path, nargs="*", help="search: results.csv files from other machines")
    parser.add_argument("--top", type=int, default=0, help="folds: take the K best configurations of the search")
    parser.add_argument("--configs", type=Path, help='folds: JSON file {"name": {setting: value}}')
    parser.add_argument("--seeds", type=int, nargs="+", default=[config.BEST_SEED])
    parser.add_argument("--only-folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.lock").unlink(missing_ok=True)  # left by an interrupted run

    if args.mode == "search":
        stay_awake()
        if args.sampler == "tpe":
            prepare_study(args)
        start(search_worker, [(i, args) for i in range(args.workers)])
    elif args.mode == "folds":
        stay_awake()
        chosen = list(json.loads(args.configs.read_text()).values()) if args.configs else []
        if args.top:
            df = finished(args.out)
            best = df[(df["fold"] == args.fold) & (df["seed"] == config.BEST_SEED)].nlargest(args.top, "acc_unique")
            chosen += [json.loads(s) for s in best["settings"]]
        jobs = mp.get_context("spawn").Queue()
        for seed in args.seeds:
            for fold in args.only_folds:
                for p in chosen:
                    jobs.put((p, fold, seed))
        for _ in range(args.workers):
            jobs.put(None)
        start(fold_worker, [(jobs, args)] * args.workers)
    summary(args.out)


if __name__ == "__main__":
    main()
