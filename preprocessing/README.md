# Preprocessing

Prepares `data/questions_clean.csv` for the models. Needs `pandas`, `scipy` and `scikit-learn`.

| File | What it does |
| --- | --- |
| `split.py` | Writes `data/train.csv` (about 80%) and `data/test.csv` (about 20%) |
| `features.py` | Builds the TF-IDF features and joins them to a classifier |

Near-identical questions share a `split_group` and always stay in the same set. A test question with a near copy in the training set is moved to the training set.

Run the split from the project root:

```
python preprocessing/split.py
```

Use the features in a script in the project root:

```python
from sklearn.linear_model import LogisticRegression
from preprocessing.features import build_pipeline
from preprocessing.split import GROUP, LABEL, TEXT, load

train = load("train")
model = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
model.fit(train[TEXT], train[LABEL])
```

Tune with cross-validation on `train.csv`, using `StratifiedGroupKFold` and `groups=train[GROUP]`. Use `test.csv` only for the final scores.
