"""Predict page: type a question, see the likely ministry areas and why."""
import html
import re

import streamlit as st

from models.predict import important_words, predict_question, similar_questions

EXAMPLES = {
    "School": "How many schools in the Kandy district do not have a science teacher, and when will these vacancies be filled?",
    "Hospital": "How many doctors and nurses work at the Jaffna hospital, and is there a shortage of medicines?",
    "Bus": "How many buses does the Sri Lanka Transport Board own, and how many of them are not running at present?",
    "Unclear": "How many officers were recruited last year, and what are their names and qualifications?",
}
MAX_LENGTH = 5000
WORDS_SHOWN = 5
SMALLEST_EFFECT = 0.1      # words that change the score by less than this are not highlighted


def use_example(text):
    st.session_state.question = st.session_state.asked = text


def percent(confidence):
    """Never show 100% or 0%, because the model is never certain."""
    if confidence > 0.99:
        return "over 99%"
    return "under 1%" if confidence < 0.01 else f"{confidence:.0%}"


def highlight(cleaned, words):
    """The cleaned question as safe HTML with the given words marked."""
    parts = re.split(r"\b(" + "|".join(map(re.escape, words)) + r")\b", cleaned) if words else [cleaned]
    mark = '<mark style="background:rgba(244,114,48,.35);color:inherit;padding:0 .2em;border-radius:.25em">{}</mark>'
    return "".join(mark.format(html.escape(p)) if p in words else html.escape(p) for p in parts)


def show_result(text):
    try:
        result = predict_question(text)
    except ValueError as error:
        st.info(str(error), icon=":material/info:")
        return

    st.subheader(f"Most likely area: {result['predictions'][0]['ministry_area']}")
    if result["unsure"]:
        st.warning("The model is unsure about this question. Check the other areas too.", icon=":material/help:")
    for p in result["predictions"]:
        st.progress(p["confidence"], text=f"{p['ministry_area']}: {percent(p['confidence'])}")

    st.subheader("Why this answer?")
    cleaned, effects = important_words(text)
    top = [w for w in sorted(effects, key=effects.get, reverse=True) if effects[w] >= SMALLEST_EFFECT][:WORDS_SHOWN]
    st.html(f"<p>{highlight(cleaned, top)}</p>")
    st.caption(("The highlighted words support this answer the most. " if top else "No single word stands out. ")
               + "This is the text the model reads: ministry names and people's names are removed first, as in training.")

    st.subheader("Similar past questions")
    for q in similar_questions(text):
        with st.container(border=True):
            st.html(f"<strong>{html.escape(q['title'])}</strong>")
            st.caption(f"{q['ministry_area']} · asked {q['asked_date']}")
            st.link_button("Open on parliament.lk", q["source_url"], icon=":material/open_in_new:")


st.title("AskParliament LK")
st.write("Find which ministry area a Sri Lankan parliamentary question belongs to.")

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("Try an example:", width="content")
    for name, example in EXAMPLES.items():
        st.button(name, on_click=use_example, args=(example,))

with st.form("ask"):
    question = st.text_area("Your question, in English", key="question", height=140, max_chars=MAX_LENGTH)
    if st.form_submit_button("Find ministry area", type="primary"):
        st.session_state.asked = question
st.caption("The model always picks from 11 areas, even if none of them fits. It was tested on full parliamentary questions "
           "of about 100 words, so treat answers to very short questions with more care.")

if "asked" in st.session_state:
    show_result(st.session_state.asked)
