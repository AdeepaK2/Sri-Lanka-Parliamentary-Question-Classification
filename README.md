# AskParliament LK

Predicts which ministry area a Sri Lankan parliamentary question belongs to, using a Gaussian Process classifier.

**Dataset:** [Sri Lankan Parliamentary Questions by Ministry Area](https://huggingface.co/datasets/kadeepa/sri-lanka-parliamentary-questions) on Hugging Face, with a data card. 3,359 questions in 11 ministry areas, collected from [parliament.lk](https://www.parliament.lk/en/business-of-parliament/parliamentary-questions).

## Project structure

| Folder | What it holds |
| --- | --- |
| `data-scraping/` | Scripts that collected and cleaned the questions |
| `data/` | The clean dataset, and the training and test sets |
| `notebooks/` | One notebook for each step |
| `reports/figures/` | Charts made by the notebooks |

## Notebooks

| Notebook | What it does |
| --- | --- |
| `01_data_exploration.ipynb` | Class sizes, question lengths, typical words, overlap between areas |
| `02_preprocessing.ipynb` | Train/test split without near copies, and TF-IDF features |

## Setup

```
pip install -r requirements.txt
jupyter notebook
```

Then open the notebooks in number order.
