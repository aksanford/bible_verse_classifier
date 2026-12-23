"""Fine-tuning pretrained transformers on one fold (experiment phase 4, run on Colab).

Each *task* is one (model, learning rate, fold). A task:

* holds out the same kind of grouped 10% early-stopping set as the networks;
* evaluates on it every half epoch, up to ``max_epochs``, and keeps the best
  checkpoint (stopping after ``patience`` evaluations without improvement);
* saves checkpoints under ``<out>/checkpoints/<task>`` so a dropped Colab
  session resumes where it stopped;
* writes out-of-fold predictions and timing to ``<out>/oof`` and
  ``<out>/results.csv``, then deletes its checkpoints.

Needs ``torch`` and ``transformers`` (``pip install -e ".[transformers]"``).
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .cv import early_stopping_split, oof_frame

# Run id -> Hugging Face model. Inputs are lowercase, so BERT is the uncased model.
MODELS = {
    "F1": "google-bert/bert-base-uncased",
    "F2": "FacebookAI/roberta-base",
    "F2b": "answerdotai/ModernBERT-base",
    "F3": "emanjavacas/MacBERTh",
    "F3b": "khosseini/bert_1760_1900",  # fallback if MacBERTh will not load
}
LEARNING_RATES = (2e-5, 3e-5, 5e-5)
RESULT_FIELDS = ["task", "run", "model", "lr", "fold", "seed", "val_acc", "best_step", "train_seconds",
                 "predict_seconds_per_1000", "n_params"]


@dataclass(frozen=True)
class Task:
    run: str
    lr: float
    fold: int
    seed: int = 62095

    @property
    def name(self) -> str:
        return f"{self.run}_lr{self.lr:g}_fold{self.fold}_seed{self.seed}"


def screening_tasks(runs=("F1", "F2", "F3"), lrs=LEARNING_RATES, fold: int = 1) -> list[Task]:
    """Stage 1: every model x learning rate on one fold."""
    return [Task(r, lr, fold) for r in runs for lr in lrs]


def full_cv_tasks(best: dict[str, float], folds=(1, 2, 3, 4, 5)) -> list[Task]:
    """Stage 2: the chosen (run -> learning rate) pairs on all folds."""
    return [Task(r, lr, k) for r, lr in best.items() for k in folds]


def done_tasks(out_dir: Path | str) -> set[str]:
    path = Path(out_dir) / "results.csv"
    return set(pd.read_csv(path)["task"]) if path.exists() else set()


def _to_dataset(df: pd.DataFrame, tokenizer, max_length: int):
    from datasets import Dataset

    ds = Dataset.from_dict({"text": df["text"].tolist(), "label": (df["version"] == "KJV").astype(int).tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length), batched=True)


def run_task(
    task: Task,
    pool: pd.DataFrame,
    out_dir: Path | str,
    model_name: str | None = None,
    max_epochs: int = 4,
    patience: int = 2,
    max_length: int = 128,
    batch_size: int = 32,
) -> dict:
    """Train, early-stop and score one task; resumes from its last checkpoint if present."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints" / task.name
    model_name = model_name or MODELS[task.run]
    set_seed(task.seed)

    train_part = pool[pool["fold"] != task.fold].reset_index(drop=True)
    val_part = pool[pool["fold"] == task.fold].reset_index(drop=True)
    fit_part, es_part = early_stopping_split(train_part, seed=task.seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    fit_ds, es_ds, val_ds = (_to_dataset(d, tokenizer, max_length) for d in (fit_part, es_part, val_part))

    steps_per_epoch = int(np.ceil(len(fit_ds) / batch_size))
    eval_steps = max(1, steps_per_epoch // 2)
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=task.lr,
        num_train_epochs=max_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        warmup_steps=int(0.06 * steps_per_epoch * max_epochs),
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        seed=task.seed,
        data_seed=task.seed,
        report_to=[],
        logging_steps=max(1, eval_steps // 4),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=fit_ds,
        eval_dataset=es_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    resume = ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)
    train_seconds = time.time() - t0

    # Reload the best checkpoint with from_pretrained rather than relying on the
    # Trainer's own reload: for checkpoints that store LayerNorm as gamma/beta
    # (bert-base-uncased), the Trainer's load_state_dict skips those weights and
    # leaves them at their last-step values (phase 4 logged "missing keys").
    if trainer.state.best_model_checkpoint:
        model = AutoModelForSequenceClassification.from_pretrained(trainer.state.best_model_checkpoint)
        trainer.model = model.to(trainer.args.device)

    t0 = time.time()
    logits = trainer.predict(val_ds).predictions
    predict_seconds = time.time() - t0
    z = logits - logits.max(axis=1, keepdims=True)
    p_kjv = np.exp(z[:, 1]) / np.exp(z).sum(axis=1)

    (out_dir / "oof").mkdir(parents=True, exist_ok=True)
    oof = oof_frame(val_part, p_kjv, task.run, task.fold, task.seed)
    oof.to_csv(out_dir / "oof" / f"{task.name}.csv.gz", index=False)
    best = trainer.state.best_model_checkpoint
    row = {
        "task": task.name,
        "run": task.run,
        "model": model_name,
        "lr": task.lr,
        "fold": task.fold,
        "seed": task.seed,
        "val_acc": float((oof["pred"] == oof["version"]).mean()),
        "best_step": int(best.rsplit("-", 1)[-1]) if best else "",
        "train_seconds": round(train_seconds, 1),
        "predict_seconds_per_1000": round(1000 * predict_seconds / len(val_part), 3),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    results = out_dir / "results.csv"
    new_file = not results.exists()
    with results.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    (out_dir / "logs").mkdir(exist_ok=True)
    (out_dir / "logs" / f"{task.name}.json").write_text(json.dumps(trainer.state.log_history))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return row
