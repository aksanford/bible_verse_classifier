import numpy as np
import pandas as pd
import pytest

from bible_verse_classifier.versions_cv import (
    PAD_MARGIN, build_vocab, ceiling_all_rows, encode_texts, length_bucketed_batches, load_version_pool, score, training_rows, verse_batches,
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


def test_verse_batches_keep_versions_together():
    ids = np.repeat(np.arange(30), 3)[np.random.default_rng(1).permutation(90)]
    batches = verse_batches(ids, ids % 5 + 1, 12, np.random.default_rng(0))
    assert sorted(np.concatenate(batches).tolist()) == list(range(90))
    assert all(np.unique(ids[b], return_counts=True)[1].tolist() == [3] * (len(b) // 3) for b in batches)


def test_score_counts_shared_wording_separately():
    part = pd.DataFrame({"text": ["a", "b", "c", "c"], "version": ["KJV", "WBT", "KJV", "WBT"], "unique": [True, True, False, False]})
    s = score(part, np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.6, 0.4]]), ["KJV", "WBT"])
    assert (s["acc_unique"], s["acc_all"], s["any_match"], s["macro"]) == (1.0, 0.75, 1.0, 1.0)


@pytest.mark.parametrize("pooling", ["max", "avg", "both"])
def test_network_ignores_the_amount_of_padding(pooling):
    tf = pytest.importorskip("tensorflow")
    from bible_verse_classifier.versions_cv import DEFAULTS, as_text_model, build_network, predict

    vocab = [f"w{i}" for i in range(18)]
    p = {**DEFAULTS, "embedding_dim": 8, "filters": 8, "kernels": "1-3-5", "pooling": pooling, "skip": 1, "context": 1}
    model = build_network(len(vocab) + 2, 3, p)
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(vocab, n)) for n in (3, 12, 40, 95)]
    X = encode_texts(texts, vocab)
    full = model.predict_on_batch(X)
    np.testing.assert_allclose(predict(model, X, batch_size=1), full, atol=1e-6)
    np.testing.assert_allclose(as_text_model(model, vocab, p).predict(tf.constant(texts), verbose=0), full, atol=1e-6)


def test_phrase_table():
    from bible_verse_classifier.versions_cv import PhraseTable

    X = np.array([[2, 3, 4, 0], [2, 3, 0, 0], [5, 1, 3, 0]])
    table = PhraseTable(X, 2)  # seen twice: words 2 and 3, phrase "2 3"
    assert len(table) == 4
    assert table(X).tolist() == [[1, 2, 0, 0, 3, 0, 0], [1, 2, 0, 0, 3, 0, 0], [0, 0, 2, 0, 0, 0, 0]]
    ratios = table.log_count_ratios(X, np.eye(2)[[0, 0, 1]])
    assert ratios[3, 0] > 0 > ratios[3, 1] and (ratios[0] == 0).all()


def test_exported_phrase_path_matches_the_network():
    tf = pytest.importorskip("tensorflow")
    from bible_verse_classifier.versions_cv import DEFAULTS, PhraseTable, as_text_model, build_network, phrase_weights, predict

    vocab, texts = ["a", "b", "c"], ["a b c", "a b a b", "c c"]
    p = {**DEFAULTS, "embedding_dim": 4, "filters": 4, "kernels": "1-2", "phrases": 2}
    X = encode_texts(texts, vocab)
    table = PhraseTable(X, 2)
    model = build_network(5, 3, p, n_phrases=len(table))
    model.phrases = table
    model.get_layer("phrase_weights").set_weights([np.random.default_rng(0).normal(size=(len(table), 3))])
    names, weights = phrase_weights(model, vocab)
    assert names == ["a", "b", "c", "a b"]
    counts = np.array([[1, 1, 1, 1], [2, 2, 0, 2], [0, 0, 2, 0]])
    scores = as_text_model(model, vocab, p).predict(tf.constant(texts), verbose=0) + counts @ weights
    prob = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(predict(model, X, phrases=table), prob, atol=1e-5)
