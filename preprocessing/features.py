"""Turn question text into TF-IDF features."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


def build_vectorizer():
    return TfidfVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",   # words only: amounts, years and dates are dropped
        ngram_range=(1, 2),                      # single words and word pairs
        min_df=2,                                # ignore terms found in only one question
        max_df=0.9,                              # ignore terms found in nearly every question
        sublinear_tf=True,                       # repeated words count less each time
    )


def build_pipeline(model):
    """Join TF-IDF and a classifier, so TF-IDF only ever learns from the training data."""
    return Pipeline([("tfidf", build_vectorizer()), ("model", model)])
