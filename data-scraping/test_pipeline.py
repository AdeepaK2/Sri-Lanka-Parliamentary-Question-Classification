"""Checks for the parsing and cleaning rules. Run: python test_pipeline.py"""
import clean
import parse

PAGE = """<div class="container white_box"><span class="badge">Date: 2025-01-10</span><span class="badge">Answered</span>
<h1>0012/2025: Rural schools</h1></div>
<div class="container white_box"><p>12/'25</p><p>Hon. A. Example,— To ask the Minister of Education,—</p>
<p>(a) Will she inform this House of the number of teacher vacancies in rural schools?</p><p>(b) If not, why?</p>
<div class="row gray_bg"><div><p><b>Asked Date</b></p><p>2025-01-10</p></div><div><p><b>Ministry</b></p><p>Education..</p></div>
<div><p><b>Legislature</b></p><p>Tenth Parliament of the D.S.R. of Sri Lanka</p></div></div></div>"""


def test_parse():
    r = parse.parse_record({"source_id": "1", "url": "u", "html": PAGE})
    assert (r["record_id"], r["question_ref"], r["title"]) == ("APLK-10-1", "0012/2025", "Rural schools")
    assert (r["ministry_raw"], r["answer_status"], r["asked_date"]) == ("Education", "Answered", "2025-01-10")
    assert "Asked Date" not in r["question_text"]


def test_opening_and_leakage():
    scrub = clean.LeakageCleaner(["Education", "Posts & Telecommunication"])
    who, body = clean.split_opening(parse.parse_record({"source_id": "1", "url": "u", "html": PAGE})["question_text"])
    assert who == "Minister of Education"
    assert scrub(body) == "the number of teacher vacancies in rural schools?"
    assert scrub("staff of the Ministry of Posts and Telecommunication in Galle") == "staff of the in galle"
    assert "923456789" not in scrub("the pensioner 923456789V of Galle")


def test_labels():
    m = {"education": "Education", "transport": "Transport", "prime minister": clean.REVIEW}
    assert clean.choose_label("Education", "Minister of Education", m) == ("Education", "")
    assert clean.choose_label("Prime Minister", "Minister of Transport", m) == ("Transport", "")
    assert clean.choose_label("Education", "Minister of Transport", m)[1] == "label_conflict"
    assert clean.choose_label("Education", "Prime Minister", m)[1] == "ambiguous_ministry"
    assert clean.choose_label("Unknown thing", "", m)[1] == "unmapped_ministry"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
