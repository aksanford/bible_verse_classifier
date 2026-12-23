import zipfile

import numpy as np

from bible_verse_classifier.pretrained import embedding_matrix, load_vectors, read_word_vectors, save_vectors


def _write_glove(path, with_header=False):
    lines = ["the 0.1 0.2 0.3", "God 1.0 1.0 1.0", "god 2.0 2.0 2.0", "thee 0.5 0.5 0.5"]
    if with_header:
        lines = ["4 3"] + lines
    path.write_text("\n".join(lines) + "\n")


def test_read_word_vectors_keeps_vocab_only_and_first_casing(tmp_path):
    f = tmp_path / "vecs.txt"
    _write_glove(f)
    vecs = read_word_vectors(f, ["the", "god", "missing"])
    assert set(vecs) == {"the", "god"}
    np.testing.assert_allclose(vecs["god"], [1.0, 1.0, 1.0])  # first (most frequent) casing wins


def test_read_word_vectors_from_zip_with_fasttext_header(tmp_path):
    f = tmp_path / "vecs.vec"
    _write_glove(f, with_header=True)
    z = tmp_path / "vecs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(f, "vecs.vec")
    assert set(read_word_vectors(z, ["thee", "the"])) == {"thee", "the"}


def test_embedding_matrix_aligns_with_vocabulary():
    vocab = ["", "[UNK]", "the", "thee", "unknownword"]
    vecs = {"the": np.array([0.1, 0.2, 0.3], np.float32), "thee": np.array([0.5, 0.5, 0.5], np.float32)}
    matrix, coverage = embedding_matrix(vocab, vecs, dim=3, seed=0)
    assert matrix.shape == (5, 3)
    np.testing.assert_array_equal(matrix[0], 0)
    np.testing.assert_allclose(matrix[2], vecs["the"])
    assert coverage == 2 / 3


def test_vector_cache_round_trip(tmp_path):
    vecs = {"a": np.ones(3, np.float32), "b": np.zeros(3, np.float32)}
    save_vectors(vecs, tmp_path / "v.npz")
    back = load_vectors(tmp_path / "v.npz")
    assert set(back) == {"a", "b"}
    np.testing.assert_array_equal(back["a"], vecs["a"])
