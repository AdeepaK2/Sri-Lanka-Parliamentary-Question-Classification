"""Load the saved GP and predict the ministry area of one question. The demo app can import this.

python -m models.predict "How many schools in Kandy do not have a science teacher?"
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "artifacts" / "gp_model.joblib"
SETTINGS_FILE = ROOT / "models" / "artifacts" / "gp_model.json"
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


def predict_question(text, top=3):
    """The most likely ministry areas with calibrated confidence, and whether the model is unsure."""
    model, meta = load_model()
    cleaned = clean_question(text)
    if model.vectorizers_[0].transform([cleaned]).nnz == 0:
        raise ValueError("The question has no words the model knows. Enter a question in English.")
    proba = model.predict_proba([cleaned])[0]
    order = proba.argsort()[::-1][:top]
    return {
        "predictions": [{"ministry_area": str(model.classes_[i]), "confidence": float(proba[i])} for i in order],
        "unsure": bool(proba.max() < meta["review_threshold"]),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    result = predict_question(sys.argv[1])
    for p in result["predictions"]:
        print(f"{p['confidence']:6.1%}  {p['ministry_area']}")
    if result["unsure"]:
        print("The model is unsure about this question.")
