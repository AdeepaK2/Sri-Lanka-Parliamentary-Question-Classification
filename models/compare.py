"""Compare the GP with the baselines by repeated, grouped cross-validation on the training set.

Run from the project root: python -m models.compare
"""
import logging

import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from models import config as c
from models.baselines import build_baselines
from models.common import build_gp, folds, load_xy, scores

log = logging.getLogger("compare")


def score_fold(models, X, y, repeat, fold, tr, te):
    """Fit every model on one fold's training part and score it on the rest."""
    return [{"model": name, "repeat": repeat, "fold": fold, **scores(y[te], clone(model).fit(X[tr], y[tr]).predict(X[te]))}
            for name, model in models.items()]


def main():
    X, y, groups = load_xy("train")
    models = {**build_baselines(), "Gaussian Process": build_gp()}
    tasks = [(repeat, fold, tr, te) for repeat in range(c.COMPARISON_REPEATS)
             for fold, (tr, te) in enumerate(folds(X, y, groups, seed=c.SEED + repeat))]
    log.info("Scoring %d models on %d folds", len(models), len(tasks))
    done = Parallel(n_jobs=c.JOBS, verbose=5)(delayed(score_fold)(models, X, y, *task) for task in tasks)

    df = pd.DataFrame([row for rows in done for row in rows])
    f1 = df.pivot(index=["repeat", "fold"], columns="model", values="macro_f1")
    gain = f1.rsub(f1["Gaussian Process"], axis=0)       # GP minus the other model, fold by fold
    summary = pd.DataFrame({
        "macro_f1": f1.mean(), "macro_f1_sd": f1.std(),
        "accuracy": df.groupby("model")["accuracy"].mean(),
        "gp_gain": gain.mean(), "folds_gp_better": (gain > 0).sum(), "folds": len(f1),
    }).sort_values("macro_f1")
    c.RESULTS.mkdir(exist_ok=True)
    summary.round(4).to_csv(c.COMPARISON_FILE)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    main()
