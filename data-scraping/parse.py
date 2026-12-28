"""Stage 3: turn saved question pages into a table, without changing any wording."""
import json
import re

import pandas as pd
from bs4 import BeautifulSoup

import config as c

TERMS = {"Seventh": "7", "Eighth": "8", "Ninth": "9", "Tenth": "10"}


def squash(text):
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ").replace("\u200b", "")).strip()


def field(soup, label):
    """Read the value printed under a bold label such as 'Ministry'."""
    b = next((b for b in soup.find_all("b") if squash(b.get_text()) == label), None)
    if b is None:
        return ""
    value = b.find_parent("p").find_next_sibling("p") if b.find_parent("p") else None
    return squash(value.get_text(" ")) if value else ""


def parse_record(rec):
    soup = BeautifulSoup(rec["html"], "html.parser")
    boxes = soup.select(".container.white_box")
    head = boxes[0]
    h1 = squash(head.find("h1").get_text(" ")) if head.find("h1") else ""
    m = re.match(r"(\S+/\d{4})\s*[:\-]\s*(.*)$", h1)
    badges = [squash(b.get_text()) for b in head.select(".badge")]
    status = next((b for b in badges if b and not b.startswith("Date")), "Unknown")

    # The question text sits before the grey details row in the second block.
    text = ""
    if len(boxes) > 1:
        body = BeautifulSoup(str(boxes[1]), "html.parser")
        for row in body.select(".gray_bg"):
            row.decompose()
        text = squash(body.get_text(" "))

    answer = ""
    for box in boxes[1:]:
        h = next((h for h in box.find_all(["h1", "h2"]) if squash(h.get_text()) == "Answer"), None)
        if h:
            a = BeautifulSoup(str(box), "html.parser")
            for row in a.select(".gray_bg, h1"):
                row.decompose()
            answer = squash(a.get_text(" "))
            if box is boxes[1]:
                text = ""

    legislature = field(soup, "Legislature")
    term = TERMS.get(legislature.split(" ")[0], "")
    return {
        "record_id": f"APLK-{term.zfill(2)}-{rec['source_id']}",
        "source_id": rec["source_id"],
        "question_ref": m.group(1) if m else "",
        "term": term,
        "session": field(soup, "Session"),
        "title": m.group(2) if m else h1,
        "question_text": text,
        "ministry_raw": field(soup, "Ministry").rstrip(". ").strip(),
        "asked_by": field(soup, "Asked by"),
        "asked_date": field(soup, "Asked Date"),
        "answered_date": field(soup, "Answered Date"),
        "answer_status": status,
        "answer_text": answer,
        "source_url": rec["url"],
        "found_in": rec.get("found_in", ""),
        "retrieved_at": rec.get("retrieved_at", ""),
    }


def main():
    with c.RAW_FILE.open(encoding="utf-8") as f:
        rows = [parse_record(json.loads(line)) for line in f if line.strip()]
    df = pd.DataFrame(rows)
    c.PARSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(c.PARSED_FILE, index=False, encoding="utf-8-sig")
    print(f"Parsed {len(df)} pages -> {c.PARSED_FILE.name}")
    return df


if __name__ == "__main__":
    main()
