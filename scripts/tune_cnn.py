"""Phase 5: tune the CNN (phase 3 winner, A2cnn) with Optuna on the CV folds.

Each trial trains one configuration on all 5 folds with seed 62095 (early
stopping as in every other run) and is scored by mean fold validation
accuracy. After each fold the running mean is reported, so a clearly weak
trial is pruned early (median pruner). The study lives in an SQLite file in
the output folder, and every finished fold is appended to ``results.csv``, so
an interrupted search resumes where it stopped.

``--confirm K`` then re-runs the K best trials with a second seed (122197),
so each finalist is scored on 5 folds x 2 seeds like every phase 3 run. The
test set is never touched.

Usage:
    python scripts/tune_cnn.py --trials 40
    python scripts/tune_cnn.py --trials 0 --confirm 3
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import optuna
import pandas as pd

from bible_verse_classifier import config
from bible_verse_classifier.architectures import builder
from bible_verse_classifier.baselines import has_archaic_marker
from bible_verse_classifier.cv import freeze_test_ids, iter_folds, load_cv_data, oof_frame, run_keras_fold

KERNELS = {"2-3-4": (2, 3, 4), "1-2-3": (1, 2, 3), "2-3-4-5": (2, 3, 4, 5), "3-5": (3, 5), "2": (2,), "3": (3,)}
FIELDS = ["trial", "fold", "seed", "val_acc", "undecided_acc", "epochs_run", "best_epoch", "seconds", "params"]


def suggest(trial: optuna.Trial) -> dict:
    return {
        "embedding_dim": trial.suggest_categorical("embedding_dim", [32, 64, 128, 256]),
        "filters": trial.suggest_categorical("filters", [32, 64, 128, 256]),
        "kernels": trial.suggest_categorical("kernels", list(KERNELS)),
        "dense_units": trial.suggest_categorical("dense_units", [32, 64, 128]),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.6, step=0.1),
        "learning_rate": trial.suggest_float("learning_rate", 2e-4, 5e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "vocab": trial.suggest_categorical("vocab", ["10k", "full"]),
    }


def fit_kwargs(p: dict) -> dict:
    params = {k: p[k] for k in ("embedding_dim", "dense_units", "dropout_rate", "learning_rate", "batch_size")}
    params["epochs"] = config.BEST_PARAMS["epochs"]  # unused with early stopping
    kwargs = {"params": params, "build": builder("A2", params, filters=p["filters"], kernels=KERNELS[p["kernels"]])}
    if p["vocab"] == "full":
        kwargs["vectorizer_kwargs"] = {"max_tokens": None}
    return kwargs


class Runner:
    def __init__(self, pool: pd.DataFrame, out: Path):
        self.pool, self.out = pool, out
        self.folds = list(iter_folds(pool))
        self.results = out / "results.csv"
        (out / "oof").mkdir(parents=True, exist_ok=True)

    def done(self) -> pd.DataFrame:
        return pd.read_csv(self.results) if self.results.exists() else pd.DataFrame(columns=FIELDS)

    def fold(self, label: str, p: dict, fold: int, train_part, val_part, seed: int) -> float:
        prev = self.done()
        hit = prev[(prev["trial"].astype(str) == label) & (prev["fold"] == fold) & (prev["seed"] == seed)]
        if len(hit):
            return float(hit["val_acc"].iloc[0])
        t0 = time.time()
        p_kjv, info = run_keras_fold(train_part, val_part, seed=seed, **fit_kwargs(p))
        oof = oof_frame(val_part, p_kjv, f"cnn_{label}", fold, seed)
        oof.to_csv(self.out / "oof" / f"cnn_{label}_seed{seed}_fold{fold}.csv.gz", index=False)
        correct = (oof["pred"] == oof["version"]).to_numpy()
        row = {
            "trial": label,
            "fold": fold,
            "seed": seed,
            "val_acc": correct.mean(),
            "undecided_acc": correct[val_part["undecided"].to_numpy()].mean(),
            "epochs_run": info["epochs_run"],
            "best_epoch": info["best_epoch"],
            "seconds": round(time.time() - t0, 1),
            "params": json.dumps(p, sort_keys=True),
        }
        new = not self.results.exists()
        with self.results.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"{label:>10} fold {fold} seed {seed}: val_acc {row['val_acc']:.4f} ({row['seconds']}s) {p}", flush=True)
        return row["val_acc"]

    def objective(self, trial: optuna.Trial) -> float:
        p = suggest(trial)
        accs = []
        for step, (fold, train_part, val_part) in enumerate(self.folds):
            accs.append(self.fold(str(trial.number), p, fold, train_part, val_part, 62095))
            trial.report(sum(accs) / len(accs), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return sum(accs) / len(accs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "outputs" / "tune_cnn")
    parser.add_argument("--trials", type=int, default=40, help="total trials wanted in the study")
    parser.add_argument("--confirm", type=int, default=0, help="re-run this many best trials with seed 122197")
    args = parser.parse_args()

    pool, test = load_cv_data(args.data_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"test set: {test['id'].nunique()} verses, sha256 {freeze_test_ids(test, args.out)[:12]}")
    pool["undecided"] = ~pool["text"].map(has_archaic_marker)
    runner = Runner(pool, args.out)

    study = optuna.create_study(
        study_name="cnn",
        storage=f"sqlite:///{args.out / 'optuna.db'}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=2412, n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    )
    # Trials left RUNNING by an interrupted session are marked failed; their finished folds are reused if resampled.
    for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING]):
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    remaining = args.trials - len([t for t in study.trials if t.state.is_finished() and t.state.name != "FAIL"])
    if remaining > 0:
        study.optimize(runner.objective, n_trials=remaining)

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    complete.sort(key=lambda t: t.value, reverse=True)
    for t in complete[: args.confirm]:
        for fold, train_part, val_part in runner.folds:
            runner.fold(str(t.number), t.params, fold, train_part, val_part, 122197)

    df = study.trials_dataframe(attrs=("number", "value", "state", "params"))
    df.sort_values("value", ascending=False).to_csv(args.out / "trials.csv", index=False)
    print(df.sort_values("value", ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
