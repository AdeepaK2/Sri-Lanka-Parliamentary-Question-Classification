"""AskParliament LK demo app. Run from the project folder:

streamlit run ui/app.py
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))      # Streamlit only looks in ui/, and the model code is in models/

from models.predict import MODEL_FILE, predict_question

st.set_page_config(page_title="AskParliament LK", page_icon=str(ROOT / "assets" / "logo.svg"))
st.logo(str(ROOT / "assets" / "logo.svg"), size="large")

if not MODEL_FILE.exists():
    st.error("There is no saved model yet. Run notebooks/04_gaussian_process.ipynb first.")
    st.stop()


@st.cache_resource(show_spinner="Loading the model. This takes a few seconds the first time.")
def warm_up():
    """The first prediction rebuilds large matrices, so make one before the user asks anything."""
    predict_question("How many schools are there?")


warm_up()

st.navigation([
    st.Page("predict_page.py", title="Predict", icon=":material/search:", default=True),
    st.Page("model_page.py", title="About the model", icon=":material/bar_chart:"),
], position="top").run()
