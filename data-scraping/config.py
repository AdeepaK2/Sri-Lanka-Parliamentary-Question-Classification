"""Settings shared by every stage of the AskParliament LK data pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / "data" / "raw" / "questions_raw.jsonl"      # one JSON object per question page
LINKS_FILE = ROOT / "data" / "raw" / "links.csv"              # every question link that was found
FAILURES_FILE = ROOT / "data" / "raw" / "failures.csv"        # pages that could not be collected
PARSED_FILE = ROOT / "data" / "interim" / "questions_parsed.csv"
PROCESSED = ROOT / "data" / "processed"
MAPPING_FILE = ROOT / "ministry_mapping.csv"

SITE = "https://www.parliament.lk"
ARCHIVE = f"{SITE}/en/business-of-parliament/parliamentary-questions"
SITEMAP = f"{SITE}/sitemap.xml"

# Polite collection: one request at a time, with a pause after each one.
DELAY_SECONDS = 1.0
TIMEOUT_SECONDS = 90          # listing pages of older terms can take over 30 seconds
MAX_RETRIES = 4
BACKOFF_SECONDS = 15
USER_AGENT = "AskParliamentLK-student-project/1.0 (University of Moratuwa, CM4371 coursework)"

# Detail-page ID ranges per term, read from the first and last listing page of each term.
# The Ninth Parliament (12870-16655) is left out: most of its records have no question text.
SITEMAP_ID_RANGES = [(403, 6556), (6557, 9489), (30463, 99999)]

# Listing pages to walk: (query, step). Step 3 takes every third page.
LISTINGS = [
    ("legislatureNo=993", 1),            # Eighth Parliament, all pages
    ("legislatureNo=995&status=2", 1),   # Tenth Parliament, answered questions, all pages
    ("legislatureNo=992", 3),            # Seventh Parliament, spread over the whole term
]
ITEMS_PER_PAGE = 16

MIN_WORDS = 8                 # shorter cleaned bodies carry no usable question
MIN_CLASS_SIZE = 100          # smaller ministry areas are set aside, not trained on
TARGET_RECORDS = 1500
