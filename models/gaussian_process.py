"""Gaussian Process classifier for short texts, compatible with scikit-learn.

A Gaussian Process (GP) does not fit one boundary. It places a probability
distribution over many smooth functions, then averages over those that explain
the training labels. The kernel says how alike two questions are:

    k(a, b) = variance * exp(-(1 - s(a, b)) / length_scale^2)
    s(a, b) = (1 - char_weight) * cosine(words) + char_weight * cosine(letter patterns)

For unit-length TF-IDF vectors, 1 - cosine is half the squared distance, so this
is an RBF kernel on the words multiplied by an RBF kernel on the letter patterns.

There is one GP per class (one-vs-rest) with a logistic likelihood. The posterior
has no exact form, so it is found with the Laplace approximation, following
Rasmussen and Williams, "Gaussian Processes for Machine Learning" (2006),
Algorithms 3.1 (training) and 3.2 (prediction).
"""
import warnings

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


def build_vectorizer():
    """TF-IDF of single words and word pairs. Numbers, stop words and very rare terms are dropped."""
    return TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[^\W\d_]{2,}\b", ngram_range=(1, 2),
                           min_df=2, max_df=0.9, sublinear_tf=True)


def build_char_vectorizer():
    """TF-IDF of 3 to 5 letter pieces, which still match when names are spelt differently."""
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)


class GaussianProcessTextClassifier(ClassifierMixin, BaseEstimator):
    """One-vs-rest Gaussian Process classifier that takes raw strings.

    Parameters
    ----------
    variance : how far the latent functions may move from zero
    length_scale : how quickly similarity fades as two questions differ
    char_weight : share of the kernel given to letter patterns, from 0 to 1
    temperature : divides the class scores before softmax; notebook 04 sets it to calibrate confidence
    max_iter, tol : limits for the Newton steps of the Laplace approximation
    """

    def __init__(self, variance=100.0, length_scale=2.0, char_weight=0.5, temperature=1.0, max_iter=30, tol=1e-3):
        self.variance = variance
        self.length_scale = length_scale
        self.char_weight = char_weight
        self.temperature = temperature
        self.max_iter = max_iter
        self.tol = tol

    # ----- kernel -----

    def _features(self, X, fit=False):
        return [v.fit_transform(X) if fit else v.transform(X) for v in self.vectorizers_]

    def _kernel(self, A, B):
        words, letters = (np.asarray((a @ b.T).todense()) for a, b in zip(A, B))
        similarity = (1 - self.char_weight) * words + self.char_weight * letters
        return self.variance * np.exp((similarity - 1) / self.length_scale ** 2)

    def _train_kernel(self):
        K = self._kernel(self.X_train_, self.X_train_)
        np.fill_diagonal(K, self.variance)
        return K

    # ----- training -----

    def fit(self, X, y):
        if self.variance <= 0 or self.length_scale <= 0 or self.temperature <= 0 or not 0 <= self.char_weight <= 1:
            raise ValueError("variance, length_scale and temperature must be above 0, and char_weight between 0 and 1")
        X, y = np.asarray(X, dtype=object), np.asarray(y)
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} questions but y has {len(y)} labels")
        self.classes_, codes = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("at least two classes are needed")

        self.vectorizers_ = [build_vectorizer(), build_char_vectorizer()]
        self.X_train_ = self._features(X, fit=True)
        K = self._train_kernel()
        fits = [self._fit_one_class(K, (codes == c).astype(float)) for c in range(len(self.classes_))]
        self.gradient_ = np.column_stack([f[0] for f in fits])
        self.sqrt_w_ = np.column_stack([f[1] for f in fits])
        self.log_marginal_likelihood_ = float(sum(f[2] for f in fits))
        self._factors = None
        return self

    def _fit_one_class(self, K, target):
        """Newton's method for the most probable latent values (Algorithm 3.1)."""
        f, previous = np.zeros(len(target)), -np.inf
        for _ in range(self.max_iter):
            p = expit(f)
            w = p * (1 - p)
            root = np.sqrt(w)
            L = self._factor(K, root)
            b = w * f + target - p
            a = b - root * cho_solve((L, True), root * (K @ b), check_finite=False)
            f = K @ a
            evidence = -0.5 * a @ f - np.logaddexp(0, -(2 * target - 1) * f).sum() - np.log(np.diag(L)).sum()
            if evidence - previous < self.tol:
                break
            previous = evidence
        else:
            warnings.warn("the Laplace approximation did not converge; raise max_iter", ConvergenceWarning)
        p = expit(f)
        return target - p, np.sqrt(p * (1 - p)), evidence

    @staticmethod
    def _factor(K, root):
        """Cholesky factor of B = I + W^(1/2) K W^(1/2), which is always safe to factorise."""
        B = K * root * root[:, None]
        B.flat[::len(root) + 1] += 1
        return cholesky(B, lower=True, overwrite_a=True, check_finite=False)

    # ----- prediction -----

    def latent(self, X):
        """Mean and variance of each class's latent function for each question (Algorithm 3.2)."""
        check_is_fitted(self, "gradient_")
        if self._factors is None:
            K = self._train_kernel()
            self._factors = [self._factor(K, root).astype(np.float32) for root in self.sqrt_w_.T]
        Ks = self._kernel(self._features(np.asarray(X, dtype=object)), self.X_train_)
        mean = Ks @ self.gradient_
        explained = [(solve_triangular(L, (Ks * root).T.astype(np.float32), lower=True, check_finite=False) ** 2).sum(axis=0)
                     for L, root in zip(self._factors, self.sqrt_w_.T)]
        return mean, np.maximum(self.variance - np.column_stack(explained), 0)

    def decision_function(self, X):
        """Class scores. A latent function with high variance is pulled towards 0, meaning 'not sure'."""
        mean, variance = self.latent(X)
        return mean / np.sqrt(1 + np.pi * variance / 8)

    def predict_proba(self, X):
        return softmax(self.decision_function(X) / self.temperature, axis=1)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    # ----- saving -----

    def __getstate__(self):
        """Leave out the large factors (hundreds of MB). They are rebuilt at the first prediction."""
        state = dict(super().__getstate__())
        if "_factors" in state:
            state["_factors"] = None
        return state
