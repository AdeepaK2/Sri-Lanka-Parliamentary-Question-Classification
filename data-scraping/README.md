# AskParliament LK: data scraping

Collects parliamentary questions from [parliament.lk](https://www.parliament.lk/en/business-of-parliament/parliamentary-questions) and turns them into a labelled English dataset for the ministry classifier.

## Files to use

| File | What it holds |
| --- | --- |
| `data/processed/questions_clean.csv` | The dataset. `body_clean` is the model input and `portfolio` is the label. |
| `data/processed/collection_report.md` | Counts at every step, and questions per ministry area |
| `data/processed/exclusion_log.csv` | Every removed question and the reason |
| `data/processed/audit_20_records.csv` | 20 random records compared with their live pages |
| `ministry_mapping.csv` | How each historical ministry name maps to a class, with the reason |

`data/interim/questions_parsed.csv` has the original wording, and `data/raw/` has the saved question blocks, all links and the pages that failed.

## Run it

```
pip install -r requirements.txt
python run_pipeline.py --offline     # rebuild the dataset from the saved pages
python run_pipeline.py --limit 100   # collect a pilot
python run_pipeline.py               # collect anything missing, then rebuild
python test_pipeline.py              # check the parsing and cleaning rules
```

A stopped run continues where it left off. Edit `ministry_mapping.csv` or `config.py`, then use `--offline` to rebuild.

## How the stages work

1. **Find links** (`collect.py`): question links come from the site's sitemap and its listing pages.
2. **Save pages** (`collect.py`): one request at a time with a pause. It backs off on server errors and stops if access is refused.
3. **Parse** (`parse.py`): reads the reference, title, question, ministry, dates and status without changing any wording.
4. **Clean** (`clean.py`): labels, removes giveaways, drops duplicates and writes the report.

**How the saved data was collected.** The pages were collected on 28 December 2026 with `browser_collector.js`, which runs in a browser tab on the site. `collect.py` does the same job in Python. It was tested against a local copy of saved pages, not yet against the live site.

## Decisions to explain in the report

- **Terms.** All listed questions from the Eighth Parliament and all answered ones from the Tenth. For the Seventh, sitemap links plus every third listing page. The Ninth is left out because most of its sampled records had no question text.
- **Labels.** The site's ministry field is checked against the minister named in the question. If they map to different areas, the question is removed.
- **Mixed ministries.** Names such as "Higher Education and Highways", and most Prime Minister questions, are removed because the label would not describe the topic.
- **Leakage.** The opening line, ministry names, MPs' names and "Will he/she state" wording are removed from `body_clean` and `title_clean`.
- **Repeated questions.** Near-identical questions share a `group_id`. Keep each group on one side of the train/test split.
- **Small classes.** Areas with fewer than 100 questions are left out (`MIN_CLASS_SIZE` in `config.py`).

## Limits

- Health has no Tenth Parliament questions, because that ministry was "Health and Mass Media". A test on the Tenth alone cannot score Health.
- Some questions name private individuals. Identity card and phone numbers are masked, but not every name is.
- The site marks its content all rights reserved. Submit the scripts and source links, and check before sharing `data/raw` or `data/interim`.
- This code was written with AI assistance (Claude). Declare this in the submission.
