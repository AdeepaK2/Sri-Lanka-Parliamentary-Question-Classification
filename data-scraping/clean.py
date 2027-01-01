"""Stage 4: label each question, remove text that gives the label away, merge duplicates.

Every record that is dropped is written to exclusion_log.csv with its reason.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

import config as c

REVIEW = "REVIEW"
DASH = r"(?:\s*,?\s*[—–―]+|\s*,\s*[-‐]+|\s[-‐]+\s|-{2,})"
OPENING = re.compile(r"^(?P<before>.{0,200}?)\bTo ask\s+(?:from\s+)?(?:the\s+)?(?P<who>.{3,250}?)" + DASH + r"\s*", re.I | re.S)
OPENING_ALT = re.compile(r"^(?P<before>[^—]{0,200}?)[—–]+\s*(?P<who>(?:Prime )?Mini?ster\b[^—]{3,250}?)" + DASH + r"\s*", re.I)

EARLY_START = re.compile(r"\(\s*a\s*\)|\b(?:Will|Is|Was|Does) (?:he|she)\b")


def normalise(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u200b": "", "\u00ad": ""}))
    return re.sub(r"\s+", " ", text).strip()


def ministry_key(name):
    """One spelling for 'Posts & Telecommunication' and 'Minister of Posts and Telecommunication'."""
    s = normalise(name).lower().replace("&", " and ")
    s = re.sub(r"^\s*(to ask\s+)?(the\s+)?(hon\.?\s+)?(state\s+|deputy\s+)?(mini?ster\s+((of|for)\s+)?)+", "", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]+", " ", s.replace("-", ""))).strip()


def load_mapping():
    m = pd.read_csv(c.MAPPING_FILE, dtype=str, keep_default_na=False)
    keys = m["ministry_raw"].map(ministry_key)
    clash = m.assign(key=keys).groupby("key")["portfolio"].nunique()
    if (clash > 1).any():
        raise ValueError(f"Ministry mapped to two classes: {list(clash[clash > 1].index)}")
    return dict(zip(keys, m["portfolio"])), sorted({normalise(n) for n in m["ministry_raw"]}, key=len, reverse=True)


def split_opening(text):
    """Separate 'Hon. X,- To ask the Minister of Y,-' from the question itself."""
    m = OPENING.match(text) or OPENING_ALT.match(text)
    if not m:
        return "", text
    who, body = m.group("who"), text[m.end():]
    # Some pages miss the dash after the ministry, so the question's first words land in 'who'.
    early = EARLY_START.search(who)
    if early:
        who, body = who[:early.start()], text[m.start("who") + early.start():]
    return who.strip(" ,.:-"), body


def choose_label(site_ministry, addressed_to, mapping):
    """Return (portfolio, exclusion reason). The question's own addressee is checked against the site field."""
    site = mapping.get(ministry_key(site_ministry))
    who = mapping.get(ministry_key(addressed_to)) if addressed_to else None
    if who == REVIEW:
        return "", "ambiguous_ministry"
    if who and site and site != REVIEW and who != site:
        return "", "label_conflict"
    if who:
        return who, ""
    if site == REVIEW:
        return "", "ambiguous_ministry"
    if site and not addressed_to:
        return site, ""
    return "", "unmapped_ministry"


def is_email(word):
    """True for something@something.something"""
    at = word.find("@", 1)
    return at > 0 and word.find(".", at + 2, -1) > 0


class LeakageCleaner:
    """Removes ministry names, people's names, formal wording and personal identifiers."""

    def __init__(self, ministry_names):
        names = "|".join(re.escape(n).replace(r"\&", "(?:&|and)").replace(" and ", " (?:&|and) ") for n in ministry_names)
        office = r"\b(?:Hon\.?\s+)?(?:(?:Prime|State|Deputy|Cabinet|Project|Line)\s+)*(?:Ministers?|Ministry|Ministries|Minster)"
        self.known = re.compile(office + r"\s+(?:of|for)\s+(?:the\s+)?(?:" + names + r")\b", re.I)
        self.other = re.compile(office + r"\s+(?:of|for)\s+(?:[A-Z][\w'-]*)(?:\s+(?:and|of|&)?\s*[A-Z][\w'-]*)*")
        self.office = re.compile(office + r"\b", re.I)

    def __call__(self, text):
        t = normalise(text)
        t = " ".join(" " if is_email(word) else word for word in t.split(" "))
        t = re.sub(r"https?://\S+", " ", t)
        t = self.known.sub(" ", t)
        t = self.other.sub(" ", t)
        t = self.office.sub(" ", t)
        # People: MPs, ministers and titled individuals named in the question.
        t = re.sub(r"\b(?:Hon|HON)\.?\s*(?:\([^)]{1,15}\)\s*)*(?:[A-Z][\w.'-]*\s*){1,6}", " ", t)
        t = re.sub(r"\b(?:Mr|MR|Mrs|MRS|Ms|Miss|MISS|Messrs)\.?\s*(?:[A-Z][\w.'-]*\s*){1,6}", " ", t)
        # Sri Lankan identity card and phone numbers.
        t = re.sub(r"\b\d{9}\s?[VvXx]\b|\b(?:19|20)\d{10}\b|\b0\d{2}[- ]?\d{7}\b", " ", t)
        # List markers: (a) (iv) (1)
        t = re.sub(r"\(\s*(?:[a-z]{1,2}|[ivxl]{1,6}|\d{1,2})\s*\)", " ", t, flags=re.I)
        # Formal wording shared by nearly every question. 'he' and 'she' can reveal the minister.
        t = re.sub(r"\bif (?:not|so),? why(?: not)?\s*\??", " ", t, flags=re.I)
        t = re.sub(r"\bwill (?:he|she)\s+(?:also\s+)?(?:kindly\s+)?(?:please\s+)?"
                   r"(?:state|admit|inform|submit|table|present|mention)\b(?:\s+(?:to\s+)?(?:this|the) (?:august )?house)?(?:\s+of)?", " ", t, flags=re.I)
        t = re.sub(r"\b(?:is|was) (?:he|she) aware(?: that| of)?\b", " ", t, flags=re.I)
        t = re.sub(r"\b(will|is|was|has|does|did|can|whether|if|that) (?:he|she)\b", r"\1", t, flags=re.I)
        t = re.sub(r"\b(?:to )?(?:this|the) house\b", " ", t, flags=re.I)
        t = re.sub(r"[_*•·|]+|[—–―]+|\s-+(?=\s)", " ", t)
        t = re.sub(r"\s+", " ", t)
        t = re.sub(r" ([,.;:?])", r"\1", t)
        t = re.sub(r"([,.;:?])(?:\s*[,.;:?])+", r"\1", t)
        return t.strip(" ,.;:-").lower()


def english_share(text):
    letters = [ch for ch in text if ch.isalpha()]
    return sum(ch.isascii() for ch in letters) / len(letters) if letters else 0.0


def group_similar(texts, threshold=0.85):
    """Give questions with nearly identical wording one shared group number."""
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    dist, idx = NearestNeighbors(radius=1 - threshold, metric="cosine").fit(X).radius_neighbors(X)
    parent = np.arange(len(texts))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, near in enumerate(idx):
        for j in near:
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [find(i) for i in range(len(texts))]


def main():
    df = pd.read_csv(c.PARSED_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    mapping, names = load_mapping()
    scrub = LeakageCleaner(names)
    excluded, funnel = [], [("Question pages collected", len(df))]

    def drop(mask, reason, detail=None):
        nonlocal df
        gone = df[mask]
        for i, r in gone.iterrows():
            excluded.append({"record_id": r.record_id, "reason": reason, "detail": detail[i] if detail is not None else "", "source_url": r.source_url})
        df = df[~mask]
        funnel.append((f"Removed: {reason}", -len(gone)))

    drop(df.duplicated("record_id"), "duplicate_id")
    opening = df["question_text"].map(split_opening)
    df["addressed_to"] = opening.str[0]
    df["body_clean"] = opening.str[1].map(scrub)
    df["title_clean"] = df["title"].map(scrub)

    raw_words = df["question_text"].str.split().str.len()
    drop(raw_words < c.MIN_WORDS, "no_question_text", df["question_text"])
    drop(df["question_text"].map(english_share) < 0.9, "not_english")

    drop(df["addressed_to"] == "", "no_formal_opening", df["question_text"].str[:150])

    label = pd.Series([choose_label(r.ministry_raw, r.addressed_to, mapping) for r in df.itertuples()], index=df.index)
    df["portfolio"], reason = label.str[0], label.str[1]
    detail = df["ministry_raw"] + " | addressed to: " + df["addressed_to"]
    for why in ("unmapped_ministry", "ambiguous_ministry", "label_conflict"):
        drop(reason.reindex(df.index) == why, why, detail)

    drop(df["body_clean"].str.split().str.len() < c.MIN_WORDS, "too_short_after_cleaning", df["body_clean"])

    # Text that is identical for two ministries cannot teach the model a topic.
    key = df["body_clean"].str.replace(r"[^a-z0-9]+", " ", regex=True)
    drop(key.map(df.groupby(key)["portfolio"].nunique()) > 1, "same_text_for_two_ministries")
    df = df.sort_values(["asked_date", "source_id"])
    key = key.reindex(df.index)
    first = df.groupby(key)["record_id"].transform("first")
    drop(key.duplicated(), "repeat_of_earlier_question", first)

    small = df["portfolio"].map(df["portfolio"].value_counts()) < c.MIN_CLASS_SIZE
    drop(small, "ministry_area_too_small", df["portfolio"])

    groups = group_similar(df["body_clean"].tolist())
    ids = df["record_id"].tolist()
    df["group_id"] = ["G-" + ids[g] for g in groups]
    funnel.append(("Usable questions", len(df)))

    c.PROCESSED.mkdir(parents=True, exist_ok=True)
    cols = ["record_id", "source_id", "question_ref", "term", "session", "title", "title_clean", "body_clean",
            "ministry_raw", "addressed_to", "portfolio", "asked_date", "answered_date", "answer_status",
            "source_url", "group_id"]
    df[cols].to_csv(c.PROCESSED / "questions_clean.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(excluded).to_csv(c.PROCESSED / "exclusion_log.csv", index=False, encoding="utf-8-sig")
    write_report(df, funnel)
    return df


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def write_report(df, funnel):
    by_term = pd.crosstab(df["portfolio"], df["term"])
    by_term = by_term[sorted(by_term.columns, key=int)]
    by_term["Total"] = by_term.sum(axis=1)
    by_term = by_term.sort_values("Total", ascending=False)
    words = df["body_clean"].str.split().str.len()
    names = {"7": "Seventh", "8": "Eighth", "9": "Ninth", "10": "Tenth"}
    status = "met" if len(df) >= c.TARGET_RECORDS else "NOT met"
    report = f"""# Collection report

{len(df):,} usable questions. The {c.TARGET_RECORDS:,} minimum is **{status}**.

## From collected pages to usable questions

{table([(a, f'{n:,}') for a, n in funnel], ['Step', 'Records'])}

Each removed record is listed with its reason in `exclusion_log.csv`.

## Questions per ministry area

{table([(i, *r) for i, r in zip(by_term.index, by_term.values.tolist())], ['Ministry area', *[names.get(t, t) for t in by_term.columns[:-1]], 'Total'])}

## Other checks

- Independent question groups: {df['group_id'].nunique():,} (near-identical questions share a group)
- Missing titles after cleaning: {(df['title_clean'] == '').sum()}
- Words per cleaned question: median {int(words.median())}, shortest {words.min()}, longest {words.max()}
- Asked between {df['asked_date'][df['asked_date'] != ''].min()} and {df['asked_date'].max()}
"""
    (c.PROCESSED / "collection_report.md").write_text(report, encoding="utf-8")
    by_term.rename(columns=names).to_csv(c.PROCESSED / "class_counts.csv", encoding="utf-8-sig")
    print(report)


if __name__ == "__main__":
    main()
