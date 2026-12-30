"""Simpler models that the Gaussian Process is compared with. Settings are fixed, not tuned."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from models.config import SEED
from preprocessing.features import build_pipeline


class XGBoostTextClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost with text labels and balanced classes. XGBoost itself only accepts labels 0, 1, 2, ..."""

    def __init__(self, n_estimators=300, learning_rate=0.1, max_depth=6, random_state=SEED):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        self.model_ = XGBClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
                                    subsample=0.8, colsample_bytree=0.5, tree_method="hist", random_state=self.random_state)
        self.model_.fit(X, codes, sample_weight=compute_sample_weight("balanced", codes))
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_baselines():
    return {
        "Majority class": build_pipeline(DummyClassifier(strategy="most_frequent")),
        "Decision tree": build_pipeline(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
        "Multinomial Naive Bayes": make_pipeline(CountVectorizer(), MultinomialNB()),
        "Random forest": build_pipeline(RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
        "XGBoost": build_pipeline(XGBoostTextClassifier()),
        "Logistic regression": build_pipeline(LogisticRegression(C=3, max_iter=1000, class_weight="balanced")),
        "Linear SVM": build_pipeline(LinearSVC(C=0.5, class_weight="balanced")),
    }
