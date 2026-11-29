"""Matplotlib/seaborn figures for training curves and model diagnostics."""

from __future__ import annotations

from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def training_curves(history, title: str = "Training history"):
    h = history.history if hasattr(history, "history") else history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    epochs = np.arange(1, len(h["loss"]) + 1)
    ax1.plot(epochs, h["accuracy"], "o-", label="train")
    ax2.plot(epochs, h["loss"], "o-", label="train")
    if "val_accuracy" in h:
        ax1.plot(epochs, h["val_accuracy"], "o-", label="validation")
        ax2.plot(epochs, h["val_loss"], "o-", label="validation")
    ax1.set(title="Accuracy", xlabel="Epoch")
    ax2.set(title="Loss", xlabel="Epoch")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def compare_histories(histories: Mapping[str, object], metric: str = "val_accuracy", title: str | None = None):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, hist in histories.items():
        values = hist.history[metric]
        ax.plot(np.arange(1, len(values) + 1), values, marker="o", label=name)
    ax.set(title=title or metric, xlabel="Epoch", ylabel=metric)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def confusion_heatmap(cm: pd.DataFrame, title: str = "Confusion matrix"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    return fig


def accuracy_confidence_by(table: pd.DataFrame, xlabel: str, title: str):
    """Line plot of accuracy and confidence from :func:`evaluate.by_length` etc."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x = table.index.astype(str)
    ax.plot(x, table["accuracy"], "o-", label="accuracy")
    ax.plot(x, table["confidence"], "s-", label="mean confidence")
    ax.set(title=title, xlabel=xlabel, ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def confidence_box(pred: pd.DataFrame, by: pd.Series, xlabel: str, title: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(x=by, y=pred["confidence"], ax=ax, color="#9ecae1")
    ax.set(title=title, xlabel=xlabel, ylabel="Confidence")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def reliability_diagram(calib: pd.DataFrame, title: str = "Reliability diagram"):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(calib["mean_confidence"], calib["accuracy"], "o-", label="model")
    ax.plot([0.5, 1], [0.5, 1], "--", color="gray", label="perfect calibration")
    ax.set(title=title, xlabel="Mean predicted probability", ylabel="Accuracy", xlim=(0.45, 1.02), ylim=(0.45, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def external_predictions(counts: pd.DataFrame, title: str = "Predictions on unseen versions"):
    fig, ax = plt.subplots(figsize=(7, 5))
    counts.plot.bar(ax=ax, rot=0)
    ax.set(title=title, xlabel="Source version", ylabel="Verses", )
    ax.legend(title="Predicted as")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def embedding_projection(coords: np.ndarray, words: list[str], categories: list[str], title: str):
    """Scatter a 2-D projection (UMAP/t-SNE) of word embeddings, coloured by category."""
    palette = {"KJV only": "tab:red", "WEB only": "tab:blue", "shared": "tab:gray"}
    fig, ax = plt.subplots(figsize=(12, 8))
    for cat, color in palette.items():
        idx = [i for i, c in enumerate(categories) if c == cat]
        ax.scatter(coords[idx, 0], coords[idx, 1], c=color, label=cat, alpha=0.6, s=40)
    for i, w in enumerate(words):
        ax.annotate(w, coords[i], fontsize=8, alpha=0.8)
    ax.set(title=title)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig
