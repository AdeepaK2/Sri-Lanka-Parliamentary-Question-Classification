"""Choose the GP settings using the training set only.

1. For each word/letter mix, pick variance and length-scale by marginal likelihood:
   how well the model explains the training labels, with a built-in penalty for complexity.
2. Pick the mix by cross-validated macro F1.

Run from the project root: python -m models.tune
"""
import logging
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from models import config as c
from models.common import folds, load_xy, save_json, scores
from models.gaussian_process import GaussianProcessTextClassifier

log = logging.getLogger("tune")


def evidence(params, X, y):
    return GaussianProcessTextClassifier(**params).fit(X, y).log_marginal_likelihood_


def fold_f1(params, X, y, tr, te):
    return scores(y[te], GaussianProcessTextClassifier(**params).fit(X[tr], y[tr]).predict(X[te]))["macro_f1"]


def main():
    X, y, groups = load_xy("train")
    grid = [{"variance": v, "length_scale": s, "char_weight": mix}
            for mix, v, s in product(c.CHAR_WEIGHTS, c.VARIANCES, c.LENGTH_SCALES)]
    with Parallel(n_jobs=c.JOBS, verbose=5) as run:
        log.info("Step 1: marginal likelihood of %d settings", len(grid))
        table = pd.DataFrame(grid)
        table["log_marginal_likelihood"] = run(delayed(evidence)(p, X, y) for p in grid)

        best = table.groupby("char_weight")["log_marginal_likelihood"].idxmax().to_list()
        splits = folds(X, y, groups)
        log.info("Step 2: cross-validated macro F1 of the best setting for each word/letter mix")
        f1 = run(delayed(fold_f1)(grid[i], X, y, tr, te) for i in best for tr, te in splits)
    table.loc[best, "cv_macro_f1"] = np.reshape(f1, (len(best), len(splits))).mean(axis=1)
    winner = table.loc[table["cv_macro_f1"].idxmax()]
    c.RESULTS.mkdir(exist_ok=True)
    table.round(4).to_csv(c.TUNING_FILE, index=False)
    save_json(c.PARAMS_FILE, {k: float(winner[k]) for k in ("variance", "length_scale", "char_weight")})
    log.info("Best settings: %s", c.PARAMS_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    main()
