"""Load the saved GP and predict the ministry area of one question. The demo app can import this.

python -m models.predict "How many schools in Kandy do not have a science teacher?"
"""
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "artifacts" / "gp_model.joblib"
SETTINGS_FILE = ROOT / "models" / "artifacts" / "gp_model.json"
TRAIN_FILE = ROOT / "data" / "train.csv"
SCRAPING = ROOT / "data-scraping"


@lru_cache(maxsize=1)
def load_model():
    """The saved model and its settings. Only open model files that you made yourself: joblib files can run code."""
    if not MODEL_FILE.exists():
        raise SystemExit("No saved model yet. Run notebooks/04_gaussian_process.ipynb")
    return joblib.load(MODEL_FILE), json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _cleaning_rules():
    if str(SCRAPING) not in sys.path:
        sys.path.append(str(SCRAPING))
    import clean
    return clean, clean.LeakageCleaner(clean.load_mapping()[1])


def clean_question(text):
    """Apply the same cleaning as the training data, including removing any ministry name."""
    clean, scrub = _cleaning_rules()
    return scrub(clean.split_opening(clean.normalise(text))[1])


def _checked_question(text):
    """The cleaned question, or an error if the model knows none of its words."""
    cleaned = clean_question(text)
    if load_model()[0].vectorizers_[0].transform([cleaned]).nnz == 0:
        raise ValueError("The question has no words the model knows. Enter a question in English.")
    return cleaned


def predict_question(text, top=3):
    """The most likely ministry areas with calibrated confidence, and whether the model is unsure."""
    model, meta = load_model()
    cleaned = _checked_question(text)
    proba = model.predict_proba([cleaned])[0]
    order = proba.argsort()[::-1][:top]
    return {
        "predictions": [{"ministry_area": str(model.classes_[i]), "confidence": float(proba[i])} for i in order],
        "unsure": bool(proba.max() < meta["review_threshold"]),
    }


@lru_cache(maxsize=1)
def _training_questions():
    """The training questions, in the same order as the rows stored in the model."""
    train = pd.read_csv(TRAIN_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if len(train) != load_model()[0].X_train_[0].shape[0]:
        raise ValueError("data/train.csv does not match the saved model. Run notebooks/04_gaussian_process.ipynb again")
    return train


def similar_questions(text, top=3):
    """The training questions most like this one, using the same similarity as the GP's kernel (0 to 1)."""
    model, _ = load_model()
    train = _training_questions()
    words, letters = ((a @ b.T).toarray()[0] for a, b in zip(model._features([_checked_question(text)]), model.X_train_))
    similarity = (1 - model.char_weight) * words + model.char_weight * letters
    return [{"title": train["title"].iloc[i], "ministry_area": train["portfolio"].iloc[i], "asked_date": train["asked_date"].iloc[i],
             "source_url": train["source_url"].iloc[i], "similarity": float(similarity[i])}
            for i in similarity.argsort()[::-1][:top]]


def important_words(text):
    """The cleaned question, and how much the top area's score drops when each word is left out.

    A positive number means the word supports the predicted area. A negative number means it points elsewhere.
    """
    model, _ = load_model()
    cleaned = _checked_question(text)
    words = list(dict.fromkeys(re.findall(r"\b[^\W\d_]{2,}\b", cleaned)))
    without = [re.sub(rf"\b{word}\b", " ", cleaned) for word in words]
    scores = model.decision_function([cleaned] + without)
    best = scores[0].argmax()
    drops = scores[0, best] - scores[1:, best]
    return cleaned, {word: float(drop) for word, drop in zip(words, drops)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    result = predict_question(sys.argv[1])
    for p in result["predictions"]:
        print(f"{p['confidence']:6.1%}  {p['ministry_area']}")
    if result["unsure"]:
        print("The model is unsure about this question.")
