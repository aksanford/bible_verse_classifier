import numpy as np
import pandas as pd
import pytest

from bible_verse_classifier.passages import (
    chapter_folds, chapter_key, chapter_split, join_verses, passage_starts, pool_predictions, random_passages,
)


def _pool(chapters=12, verses=7):
    rows = [(b * 1_000_000 + c * 1000 + v, b, c, v, version, f"{version} {b} {c} {v}")
            for b in (1, 2) for c in range(1, chapters + 1) for v in range(1, verses + 1) for version in ("KJV", "WEB")]
    df = pd.DataFrame(rows, columns=["id", "book", "chapter", "verse", "version", "text"])
    return df.assign(grp=df["id"], fold=0).sample(frac=1, random_state=0).reset_index(drop=True)


def test_chapter_folds_keep_chapters_whole_and_drop_shared_groups():
    pool = _pool()
    pool.loc[pool["id"] == 1001001, "grp"] = 2005003  # the same wording in two chapters
    pool = chapter_folds(pool, 4)
    assert set(pool["fold"]) == {1, 2, 3, 4}
    assert pool.groupby(chapter_key(pool))["fold"].nunique().max() == 1
    fold = int(pool.loc[pool["id"] == 2005003, "fold"].iloc[0])
    train, val = chapter_split(pool, fold)
    assert not set(chapter_key(train)) & set(chapter_key(val))
    assert 1001001 not in set(train["id"])
    assert (train["grp"] == chapter_key(train)).all()


def test_passages_stay_in_one_version_and_chapter_and_in_order():
    pool = _pool()
    runs = passage_starts(pool, 3)
    assert runs.shape == (2 * 2 * 12 * 2, 3)  # 7 verses give two runs of 3
    cut = random_passages(pool, 4, np.random.default_rng(0))
    assert {len(r) for r in cut} <= {2, 3, 4}
    for rows in [*runs, *cut]:
        part = pool.iloc[rows]
        assert part["version"].nunique() == 1 and len(set(chapter_key(part))) == 1
        assert (np.diff(part["id"]) == 1).all()
    used = np.concatenate(cut)
    assert len(used) == len(set(used))


def test_join_verses():
    X = np.array([[3, 4, 0], [5, 0, 0], [6, 7, 8]])
    assert join_verses(X, [[0, 1], [1, 2]]).tolist() == [[3, 4, 5, 0], [5, 6, 7, 8]]


def test_pooling_rules():
    prob = np.array([[[0.6, 0.4], [0.6, 0.4], [0.01, 0.99]]])
    picks = {rule: int(pool_predictions(prob, rule).argmax()) for rule in ("vote", "mean", "product", "most_confident")}
    assert picks == {"vote": 0, "mean": 1, "product": 1, "most_confident": 1}
    one = np.array([[[0.3, 0.7]]])
    assert pool_predictions(one, "product")[0] == pytest.approx([0.3, 0.7])
