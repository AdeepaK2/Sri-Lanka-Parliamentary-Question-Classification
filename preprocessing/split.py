"""Split the clean dataset into train and test sets.

Class proportions are kept similar in both sets, and near-identical questions
always stay in the same set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

DATA = Path(__file__).resolve().parent.parent / "data"
TEXT, LABEL, GROUP = "body_clean", "portfolio", "split_group"
SOURCE_GROUP = "group_id"   # groups made during scraping, compared on full wording
SIMILARITY = 0.80           # questions this similar, ignoring filler words, share a split_group
FOLDS = 5                   # one fold of five is the test set: about 20%
SEED = 42


def load(name):
    """Load 'questions_clean', 'train' or 'test' from the data folder."""
    return pd.read_csv(DATA / f"{name}.csv", encoding="utf-8-sig")


def group_near_copies(df):
    """Join the existing groups whose questions match once filler words and numbers are ignored."""
    X = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[^\W\d_]{2,}\b", sublinear_tf=True).fit_transform(df[TEXT])
    near = NearestNeighbors(radius=1 - SIMILARITY, metric="cosine").fit(X).radius_neighbors_graph(X).tocoo()
    codes, names = pd.factorize(df[SOURCE_GROUP])
    links = coo_matrix((np.ones(near.nnz), (codes[near.row], codes[near.col])), shape=(len(names), len(names)))
    _, joined = connected_components(links, directed=False)
    first = pd.Series(names).groupby(joined).transform("first")
    return first.to_numpy()[codes]


def split(df):
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    train_rows, test_rows = next(folds.split(df[TEXT], df[LABEL], groups=df[SOURCE_GROUP]))
    df = df.assign(**{GROUP: group_near_copies(df)})
    # A test question with a near copy in the training set would be too easy, so it joins the training set.
    is_test = np.zeros(len(df), dtype=bool)
    is_test[test_rows] = True
    is_test &= ~df[GROUP].isin(set(df[GROUP].iloc[train_rows])).to_numpy()
    return df[~is_test], df[is_test]


def main():
    train, test = split(load("questions_clean"))
    assert not set(train[GROUP]) & set(test[GROUP]), "a question group is in both sets"
    train.to_csv(DATA / "train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(DATA / "test.csv", index=False, encoding="utf-8-sig")

    counts = pd.DataFrame({"train": train[LABEL].value_counts(), "test": test[LABEL].value_counts()})
    counts["test_share"] = (counts["test"] / counts.sum(axis=1)).round(3)
    print(counts.to_string())
    print(f"\nTrain: {len(train):,}  Test: {len(test):,}")


if __name__ == "__main__":
    main()
