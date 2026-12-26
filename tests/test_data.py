import pandas as pd
import pytest

from bible_verse_classifier.data import load_external, load_splits, load_version_splits, make_splits, parallel_view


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


def test_load_version_splits(tmp_path):
    (tmp_path / "all_versions.csv").write_text(
        "id,b,c,v,split,fold,grp,repeats_test,version,t\n"
        "1,1,1,1,train,2,1,FALSE,KJV,a\n1,1,1,1,train,2,1,FALSE,ASV,null\n1,1,1,1,train,2,1,FALSE,BBE,c\n"
        "2,1,1,2,val,3,1,FALSE,KJV,a\n"  # shares wording with verse 1, so it joins that fold
        "3,1,1,3,train,1,3,TRUE,KJV,x\n"  # repeats a test verse
        "4,1,1,4,test,,3,FALSE,KJV,x\n"
        "5,1,1,5,,,5,FALSE,KJV,e\n"
    )
    splits = load_version_splits(["KJV", "ASV"], tmp_path)
    assert list(splits["train"]["version"]) == ["KJV", "ASV"]
    assert splits["train"]["text"].tolist() == ["a", "null"]
    assert splits["val"]["fold"].tolist() == [2]
    assert splits["test"]["id"].tolist() == [4] and splits["test"]["fold"].isna().all()
    with pytest.raises(ValueError, match="NIV"):
        load_version_splits(["KJV", "NIV"], tmp_path)
