import hashlib

import numpy as np
import pandas as pd
import pytest

from bible_verse_classifier.baselines import BASELINES, has_archaic_marker
from bible_verse_classifier.cv import (
    check_folds,
    cv_pool,
    early_stopping_split,
    freeze_test_ids,
    iter_folds,
    oof_frame,
)


def _corpus(n_books=4, verses_per_book=60):
    rows = []
    for b in range(1, n_books + 1):
        for v in range(1, verses_per_book + 1):
            vid = b * 1_000_000 + 1_000 + v
            rows.append({"id": vid, "book": b, "version": "KJV", "text": f"and he saith unto them {b} {v}"})
            rows.append({"id": vid, "book": b, "version": "WEB", "text": f"he says to them {b} {v}"})
    return pd.DataFrame(rows)


def _splits_and_folds(k=5):
    corpus = _corpus()
    ids = corpus["id"].unique()
    test_ids = set(ids[::10])
    pool = corpus[~corpus["id"].isin(test_ids)]
    folds = pd.DataFrame({"id": pool["id"].unique()})
    folds["grp"] = folds["id"]
    folds["fold"] = np.arange(len(folds)) % k + 1
    splits = {
        "train": pool[pool["id"] % 2 == 0],
        "val": pool[pool["id"] % 2 == 1],
        "test": corpus[corpus["id"].isin(test_ids)],
    }
    return splits, folds


def test_cv_pool_attaches_folds_and_keeps_versions_together():
    splits, folds = _splits_and_folds()
    pool = cv_pool(splits, folds)
    assert len(pool) == len(splits["train"]) + len(splits["val"])
    assert (pool.groupby("id")["fold"].nunique() == 1).all()


def test_folds_partition_the_pool():
    splits, folds = _splits_and_folds()
    pool = cv_pool(splits, folds)
    seen = []
    for k, train_part, val_part in iter_folds(pool):
        assert not set(train_part["id"]) & set(val_part["id"])
        seen.extend(val_part["id"].unique())
    assert sorted(seen) == sorted(pool["id"].unique())


def test_check_folds_rejects_test_leak():
    splits, folds = _splits_and_folds()
    leaked = splits["test"]["id"].iloc[0]
    splits["train"] = pd.concat([splits["train"], splits["test"][splits["test"]["id"] == leaked]])
    folds = pd.concat([folds, pd.DataFrame({"id": [leaked], "grp": [leaked], "fold": [1]})])
    with pytest.raises(ValueError, match="test"):
        cv_pool(splits, folds)


def test_check_folds_rejects_split_group():
    splits, folds = _splits_and_folds()
    folds.loc[folds.index[:2], "grp"] = folds["id"].iloc[0]
    folds.loc[folds.index[:2], "fold"] = [1, 2]
    with pytest.raises(ValueError, match="group"):
        cv_pool(splits, folds)


def test_check_folds_rejects_missing_fold():
    splits, folds = _splits_and_folds()
    with pytest.raises(ValueError, match="no fold"):
        cv_pool(splits, folds.iloc[1:])


def test_early_stopping_split_is_grouped_and_about_ten_percent():
    splits, folds = _splits_and_folds()
    pool = cv_pool(splits, folds)
    pool.loc[pool["id"].isin(pool["id"].unique()[:4]), "grp"] = -1  # one multi-verse group
    _, train_part, _ = next(iter_folds(pool))
    fit, held = early_stopping_split(train_part, seed=1)
    assert not set(fit["grp"]) & set(held["grp"])
    assert 0.05 < held["id"].nunique() / train_part["id"].nunique() < 0.15
    assert held["book"].nunique() == train_part["book"].nunique()


def test_freeze_test_ids_is_stable(tmp_path):
    test = _corpus().head(20)
    assert freeze_test_ids(test, tmp_path / "a") == freeze_test_ids(test.sample(frac=1, random_state=0), tmp_path / "b")


def test_freeze_test_ids_writes_lf_bytes(tmp_path):
    test = _corpus().head(3)
    digest = freeze_test_ids(test, tmp_path)
    expected = ("\n".join(map(str, sorted(test["id"].unique()))) + "\n").encode()
    assert (tmp_path / "test_ids.txt").read_bytes() == expected
    assert digest == hashlib.sha256(expected).hexdigest()
    assert (tmp_path / "test_ids.sha256").read_bytes() == f"{digest}  test_ids.txt\n".encode()


def test_oof_frame_thresholds_at_one_half():
    val = _corpus(n_books=1, verses_per_book=2)
    oof = oof_frame(val, np.array([0.9, 0.1, 0.4, 0.6]), "L1", 1, None)
    assert oof["pred"].tolist() == ["KJV", "WEB", "WEB", "KJV"]
    assert (oof["seed"] == -1).all()


def test_archaic_rule():
    assert has_archaic_marker("and he goeth unto them")
    assert has_archaic_marker("thou art")
    assert not has_archaic_marker("he says to them")
    assert not has_archaic_marker("the priest went west to bethel")


@pytest.mark.parametrize("run", sorted(BASELINES))
def test_baselines_return_one_score_per_row(run):
    corpus = _corpus()
    train, val = corpus.iloc[:300], corpus.iloc[300:]
    p = BASELINES[run](train, val)
    assert p.shape == (len(val),)
    assert ((p >= 0) & (p <= 1)).all()
