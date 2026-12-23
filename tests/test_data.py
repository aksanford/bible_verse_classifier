import pandas as pd

from bible_verse_classifier.data import load_external, load_splits, make_splits, parallel_view


def _toy_corpus(n_books=3, verses_per_book=50):
    rows = []
    for b in range(1, n_books + 1):
        for v in range(1, verses_per_book + 1):
            vid = b * 1_000_000 + 1_000 + v
            for version in ("KJV", "WEB"):
                rows.append({"id": vid, "book": b, "chapter": 1, "text": f"{version} {v}", "version": version})
    return pd.DataFrame(rows)


def test_make_splits_keeps_verse_pairs_together():
    splits = make_splits(_toy_corpus())
    ids = [set(df["id"]) for df in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for df in splits.values():
        assert (df.groupby("id")["version"].nunique() == 2).all()


def test_make_splits_is_stratified_by_book():
    splits = make_splits(_toy_corpus(n_books=4, verses_per_book=100))
    for name, expected in {"train": 80, "val": 10, "test": 10}.items():
        per_book = splits[name].drop_duplicates("id").groupby("book").size()
        assert (per_book == expected).all()


def test_parallel_view_has_one_column_per_version():
    par = parallel_view(_toy_corpus(n_books=1, verses_per_book=3))
    assert list(par.columns) == ["KJV", "WEB"]
    assert len(par) == 3


def test_loaders_read_r_output_layout(tmp_path):
    split_row = "id,b,c,v,version,t\n1001001,1,1,1,KJV,in the beginning God created\n"
    for f in ("d_trn.csv", "d_val.csv", "d_test.csv"):
        (tmp_path / f).write_text(split_row)
    ext_row = "id,b,c,v,t\n1001001,1,1,1,at the first God made\n"
    for f in ("bbe_cln.csv", "wbt_cln.csv"):
        (tmp_path / f).write_text(ext_row)

    train = load_splits(tmp_path)["train"]
    assert train.loc[0, "version"] == "KJV" and train.loc[0, "book"] == 1 and train.loc[0, "verse"] == 1

    bbe = load_external(tmp_path)["BBE"]
    assert bbe.loc[0, "version"] == "BBE" and bbe.loc[0, "verse"] == 1
