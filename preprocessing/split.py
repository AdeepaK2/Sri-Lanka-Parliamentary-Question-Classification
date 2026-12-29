"""Split the clean dataset into train and test sets.

Class proportions are kept similar in both sets, and near-identical questions
(same group_id) always stay in the same set.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path(__file__).resolve().parent.parent / "data"
TEXT, LABEL, GROUP = "body_clean", "portfolio", "group_id"
FOLDS = 5          # one fold of five is the test set: 20%
SEED = 42


def load(name):
    """Load 'questions_clean', 'train' or 'test' from the data folder."""
    return pd.read_csv(DATA / f"{name}.csv", encoding="utf-8-sig")


def split(df):
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    train_rows, test_rows = next(folds.split(df[TEXT], df[LABEL], groups=df[GROUP]))
    return df.iloc[train_rows], df.iloc[test_rows]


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
