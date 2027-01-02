![AskParliament LK banner](assets/banner.svg)

# AskParliament LK

Predicts which ministry area a Sri Lankan parliamentary question belongs to, using a Gaussian Process classifier.

**Live demo:** [Open the AskParliament LK app](https://sri-lanka-parliamentary-question-classification.streamlit.app/)

**Dataset:** [Sri Lankan Parliamentary Questions by Ministry Area](https://huggingface.co/datasets/kadeepa/sri-lanka-parliamentary-questions) on Hugging Face, with a data card. 3,359 questions in 11 ministry areas. I collected this dataset myself by scraping the source, [parliament.lk](https://www.parliament.lk/en/business-of-parliament/parliamentary-questions), then cleaned it and grouped the ministries into the 11 areas. The scripts are in `data-scraping/`.

## Project structure

| Folder | What it holds |
| --- | --- |
| `data-scraping/` | Scripts that collected and cleaned the questions |
| `data/` | The clean dataset, and the training and test sets |
| `notebooks/` | One notebook for each step |
| `models/` | The Gaussian Process code, the saved model, `predict.py` for the app, and all results |
| `ui/` | The Streamlit demo app |
| `reports/figures/` | Charts made by the notebooks |
| `assets/` | Logo and banner |

## Notebooks

| Notebook | What it does |
| --- | --- |
| `01_data_exploration.ipynb` | Class sizes, question lengths, typical words, overlap between areas |
| `02_preprocessing.ipynb` | Train/test split without near copies, and TF-IDF features |
| `03_baseline_models.ipynb` | Seven simpler models to compare with |
| `04_gaussian_process.ipynb` | The main model: tuning, calibration and saving |
| `05_final_evaluation.ipynb` | Test scores, confusion matrix and confidence |
| `06_error_analysis.ipynb` | Why the model makes mistakes, and whether more data would help |
| `07_shap_analysis.ipynb` | Which words drive each prediction, using SHAP |

## Results

| Model | Cross-validation macro F1 | Test macro F1 | 95% interval on test |
| --- | --- | --- | --- |
| Decision tree | 0.548 | 0.604 | 0.52 to 0.64 |
| Multinomial Naive Bayes | 0.626 | 0.615 | 0.57 to 0.69 |
| Random forest | 0.686 | 0.740 | 0.65 to 0.77 |
| XGBoost | 0.690 | 0.747 | 0.67 to 0.78 |
| Logistic regression | 0.750 | 0.789 | 0.71 to 0.82 |
| Linear SVM | 0.748 | 0.802 | 0.73 to 0.83 |
| **Gaussian Process** | **0.756** | **0.817** | 0.75 to 0.84 |

The lead over the linear SVM is small enough to be chance.

## Setup

```
pip install -r requirements.txt
jupyter notebook
```

Then open the notebooks in number order.

To predict one question with the saved model:

```
python -m models.predict "How many schools in Kandy do not have a science teacher?"
```

## Demo app

```
pip install -r ui/requirements.txt
streamlit run ui/app.py
```

Type a question to see the three most likely ministry areas, how sure the model is, the words that mattered most, and similar past questions. The **About the model** page shows the test scores and limits.

To test the app:

```
pip install pytest
python -m pytest ui/test_app.py
```

## References

- C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks", ICML 2017.
- T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System", KDD 2016.
- S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions", NeurIPS 2017.

LLM support was used in this project for understanding the concepts, auto-completion, and writing parts of the code and text.
