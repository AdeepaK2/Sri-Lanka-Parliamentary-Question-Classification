"""Small helpers used by the tuning, training and evaluation scripts."""
import hashlib
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from models import config as c
from models.gaussian_process import GaussianProcessTextClassifier
from preprocessing.split import DATA, GROUP, LABEL, TEXT, load


def load_xy(name):
    """Questions, labels and near-copy groups of 'train' or 'test'."""
    df = load(name)
    if GROUP not in df:
        raise SystemExit(f"data/{name}.csv has no {GROUP} column. Run: python preprocessing/split.py")
    return df[TEXT].to_numpy(object), df[LABEL].to_numpy(object), df[GROUP].to_numpy(object)


def folds(X, y, groups, seed=c.SEED):
    return list(StratifiedGroupKFold(c.FOLDS, shuffle=True, random_state=seed).split(X, y, groups))


def best_params():
    if not c.PARAMS_FILE.exists():
        raise SystemExit("No tuned settings yet. Run: python -m models.tune")
    return json.loads(c.PARAMS_FILE.read_text(encoding="utf-8"))


def build_gp(**extra):
    return GaussianProcessTextClassifier(**best_params(), **extra)


def scores(y, predicted):
    return {"macro_f1": f1_score(y, predicted, average="macro"), "accuracy": accuracy_score(y, predicted)}


def calibration_error(proba, correct, bins=10):
    """Average gap between how sure the model says it is and how often it is right (ECE)."""
    sure = proba.max(axis=1)
    which = np.minimum((sure * bins).astype(int), bins - 1)
    return float(sum((which == b).mean() * abs(correct[which == b].mean() - sure[which == b].mean())
                     for b in np.unique(which)))


def file_hash(name):
    """SHA-256 of a data file. Line endings are ignored because Git on Windows changes them."""
    return hashlib.sha256((DATA / f"{name}.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
