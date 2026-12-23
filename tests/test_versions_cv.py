import numpy as np
import pandas as pd
import pytest

from bible_verse_classifier.versions_cv import (
    PAD_MARGIN, build_vocab, ceiling_all_rows, encode_texts, length_bucketed_batches, load_version_pool, score, training_rows,
)

HEADER = "id,b,c,v,split,fold,grp,repeats_test,version,t\n"


def _pool(tmp_path, rows):
    (tmp_path / "all_versions.csv").write_text(HEADER + rows)
    return load_version_pool(tmp_path, ["KJV", "WBT"])


def test_pool_flags_shared_wording_and_leaves_test_out(tmp_path):
    pool = _pool(tmp_path,
        "1,1,1,1,train,2,1,FALSE,KJV,unto him\n1,1,1,1,train,2,1,FALSE,WBT,to him\n"
        "2,1,1,2,val,3,2,FALSE,KJV,same words\n2,1,1,2,val,3,2,FALSE,WBT,same words\n"
        "3,1,1,3,train,1,3,TRUE,KJV,x\n4,1,1,4,test,,3,FALSE,KJV,x\n5,1,1,5,,,5,FALSE,KJV,e\n")
    assert pool["id"].tolist() == [1, 1, 2, 2]
    assert pool["unique"].tolist() == [True, True, False, False]
    assert training_rows(pool)["text"].tolist() == ["unto him", "to him"]
    assert ceiling_all_rows(pool) == 0.75


def test_pool_rejects_wording_shared_with_test(tmp_path):
    with pytest.raises(ValueError, match="test set"):
        _pool(tmp_path, "1,1,1,1,train,2,1,FALSE,KJV,x\n4,1,1,4,test,,4,FALSE,KJV,x\n")


def test_groups_share_a_fold(tmp_path):
    pool = _pool(tmp_path, "1,1,1,1,train,2,1,FALSE,KJV,a\n2,1,1,2,val,3,1,FALSE,KJV,a\n")
    assert pool["fold"].tolist() == [2, 2]


def test_encoding_and_batches():
    vocab = build_vocab(["to him to", "unto him"], min_count=2)
    assert vocab == ["him", "to"]
    assert encode_texts(["to unto him"], vocab, 5).tolist() == [[3, 1, 2, 0, 0]]
    batches = length_bucketed_batches(np.arange(103) % 7, 10, np.random.default_rng(0), window=3)
    assert sorted(np.concatenate(batches).tolist()) == list(range(103))


def test_score_counts_shared_wording_separately():
    part = pd.DataFrame({"text": ["a", "b", "c", "c"], "version": ["KJV", "WBT", "KJV", "WBT"], "unique": [True, True, False, False]})
    s = score(part, np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.6, 0.4]]), ["KJV", "WBT"])
    assert (s["acc_unique"], s["acc_all"], s["any_match"], s["macro"]) == (1.0, 0.75, 1.0, 1.0)


def test_network_ignores_the_amount_of_padding():
    pytest.importorskip("tensorflow")
    from bible_verse_classifier.versions_cv import DEFAULTS, build_network

    model = build_network(20, 3, {**DEFAULTS, "embedding_dim": 8, "filters": 8, "kernels": "1-3-5"})
    X = np.zeros((4, 60), dtype=np.int32)
    X[:, :12] = np.random.default_rng(0).integers(1, 20, (4, 12))
    np.testing.assert_allclose(model.predict_on_batch(X), model.predict_on_batch(X[:, : 12 + PAD_MARGIN]), atol=1e-6)
