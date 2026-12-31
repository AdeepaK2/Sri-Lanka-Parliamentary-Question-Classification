# Models

Predicts which of 11 ministry areas a parliamentary question belongs to. The main model is a **Gaussian Process (GP) classifier**, compared with simpler baselines.

Run everything from the project root:

```
pip install -r requirements.txt
python preprocessing/split.py       # train and test sets
python -m models.tune               # choose settings (about 7 minutes on 8 CPU cores)
python -m models.compare            # cross-validation against the baselines
python -m models.train              # calibrate, train and save the model
python -m models.evaluate           # final test scores: run once, at the end
python -m models.test_models        # checks
python -m models.predict "How many schools in Kandy do not have a science teacher?"
```

The saved model and results are included, so `predict` works straight away. If scikit-learn warns about a version mismatch, run `python -m models.train`. Also run it again if `train.csv` changes.

## Files

| File | What it does |
| --- | --- |
| `gaussian_process.py` | The GP classifier, written from the published algorithm |
| `baselines.py` | The simpler models |
| `config.py` | Paths, seeds and the tuning grid |
| `common.py` | Shared helpers |
| `tune.py`, `compare.py`, `train.py`, `evaluate.py` | One script per stage |
| `predict.py` | `predict_question(text)`, for the demo app |
| `artifacts/` | Saved model and its settings |
| `results/` | Tuning, cross-validation and test results |

## How the GP works

- **Idea:** an SVM picks one best boundary. A GP keeps every plausible boundary, weighted by how well it explains the data, and averages them.
- **Kernel:** an RBF kernel on words multiplied by an RBF kernel on 3 to 5 letter pieces, so differently spelt names still match.
- **Many classes:** one GP per ministry area against the rest.
- **Laplace approximation:** the exact answer has no formula, so it is approximated by a bell curve around the most probable solution.
- **Tuning:** marginal likelihood chooses the variance and length-scale. Cross-validated macro F1 chooses the word/letter mix.
- **Calibration:** one number, the temperature, is fitted on cross-validated scores so that confidence matches accuracy more closely.

## Results

| Model | Cross-validation macro F1 | Test macro F1 | 95% interval on test |
| --- | --- | --- | --- |
| Majority class | 0.025 | 0.025 | 0.02 to 0.03 |
| Decision tree | 0.548 | 0.604 | 0.52 to 0.64 |
| Multinomial Naive Bayes | 0.626 | 0.615 | 0.57 to 0.69 |
| Random forest | 0.686 | 0.740 | 0.65 to 0.77 |
| XGBoost | 0.690 | 0.745 | 0.67 to 0.78 |
| Logistic regression | 0.750 | 0.789 | 0.71 to 0.82 |
| Linear SVM | 0.748 | 0.802 | 0.73 to 0.83 |
| **Gaussian Process** | 0.756 | 0.817 | 0.75 to 0.84 |

- On the test set, the GP beats the decision tree by 0.21 macro F1. Its lead over the linear SVM is small, and the 95% interval for it (-0.008 to 0.053) includes zero, so the two are not clearly different.
- The right area is in the top 3 for 96% of test questions.
- The GP marks 73% of test questions as sure and gets 90% of them right, against 55% of the rest.

## Limits

- Finance and economy, and Culture, sport and social welfare, are the weakest areas because their topics overlap with others.
- The tuning grid stops at length-scale 3. Past it the likelihood rises slightly as the kernel becomes almost linear, and F1 does not improve.
- The cross-validation score of the GP is slightly generous, because its settings were chosen on the same training set.
- Confidence is still a little too high on the test set (calibration error 0.07).
- Training time grows with the cube of the number of questions, so this suits thousands of questions, not hundreds of thousands.

## References

- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006. Algorithms 3.1 and 3.2.
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks", ICML 2017. Temperature scaling.
- T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System", KDD 2016.
- scikit-learn, for TF-IDF, the other baselines and the metrics.

This code was written with AI assistance (Claude). Declare this in the submission.
