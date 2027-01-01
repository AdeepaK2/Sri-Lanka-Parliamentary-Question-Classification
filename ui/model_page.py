"""About the model page: test scores, comparison, hard areas and limits. All scores come from the saved result files."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from models.predict import ROOT

RESULTS, FIGURES = ROOT / "models" / "results", ROOT / "reports" / "figures"
GP = "Gaussian Process"
BLUE = "#257de0"
TWO_LINES = "length(datum.label) > 33 ? split(replace(datum.label, ' and ', ' and|'), '|') : datum.label"     # long area names

metrics = json.loads((RESULTS / "test_metrics.json").read_text(encoding="utf-8"))
models = pd.read_csv(RESULTS / "test_comparison.csv").sort_values("macro_f1", ascending=False)
areas = pd.read_csv(RESULTS / "test_per_class.csv").rename(columns={"class": "area", "f1-score": "f1"})

st.title("About the model")
st.write(f"The model is a Gaussian Process classifier. It compares a new question with past questions it has learned from, "
         f"and it also says how sure it is. These scores come from {areas['support'].sum():.0f} test questions that were "
         f"not used for training.")

tiles = [
    ("Macro F1", f"{metrics['Macro F1']:.3f}", "The average F1 score of the areas, so small areas count as much as large ones. 1 is perfect."),
    ("Accuracy", f"{metrics['Accuracy']:.0%}", "The share of questions where the first answer is right."),
    ("Right in top 3", f"{metrics['Right area in the top 3']:.0%}", "The share of questions where the right area is one of the three shown."),
    ("Right when sure", f"{metrics['Accuracy when sure']:.0%}", "Accuracy on the questions without the unsure warning."),
]
for column, (label, value, explanation) in zip(st.columns(len(tiles)), tiles):
    column.metric(label, value, help=explanation)

st.subheader("Compared with simpler models")
st.dataframe(
    pd.DataFrame({
        "Model": models["model"],
        "Macro F1": models["macro_f1"].map("{:.3f}".format),
        "95% interval": [f"{low:.2f} to {high:.2f}" for low, high in zip(models["macro_f1_low"], models["macro_f1_high"])],
        "Accuracy": models["accuracy"].map("{:.1%}".format),
    }), hide_index=True, width="stretch")
close = models[(models["model"] != GP) & (models["gp_gain_low"] <= 0)]["model"].tolist()
if close:
    st.write(f"The Gaussian Process has the highest score, but its lead over the **{' and '.join(close)}** is small enough to be chance.")
st.caption("The 95% interval shows how much a score could change with a different set of test questions.")

st.subheader("Score for each area")
bars = alt.Chart(areas).encode(
    x=alt.X("f1:Q", title="F1 score (1 is perfect)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(values=[0, 0.5, 1])),
    y=alt.Y("area:N", title=None, sort="-x", axis=alt.Axis(labelExpr=TWO_LINES, labelLimit=200, labelOverlap=False, ticks=False, domain=False)),
    tooltip=[alt.Tooltip("area", title="Area"), alt.Tooltip("f1", title="F1", format=".2f"),
             alt.Tooltip("precision", title="Precision", format=".2f"), alt.Tooltip("recall", title="Recall", format=".2f"),
             alt.Tooltip("support", title="Test questions", format=".0f")],
)
labels = bars.mark_text(align="right", dx=-6, color="white", fontWeight="bold").encode(text=alt.Text("f1:Q", format=".2f"))
st.altair_chart((bars.mark_bar(color=BLUE, size=16, cornerRadiusEnd=4) + labels).properties(height=430), width="stretch")
worst = areas.sort_values("f1")["area"].iloc[:2].tolist()
st.write(f"The hardest areas are **{worst[0]}** and **{worst[1]}**.")

st.subheader("Which areas are mixed up")
st.image(str(FIGURES / "confusion_matrix.png"))
st.caption("Each row is the real area and each column is the model's answer. Numbers on the diagonal are correct answers.")

st.subheader("Can the confidence be trusted?")
st.image(str(FIGURES / "calibration.png"), width=480)
st.write(f"Mostly. The model is right {metrics['Accuracy when sure']:.0%} of the time when it is sure, "
         f"and {metrics['Accuracy when unsure']:.0%} when it is unsure.")
st.caption("On the dashed line, confidence matches real accuracy exactly. Above 90% confidence the model is slightly too confident.")

st.subheader("Limits")
st.markdown(f"""
- It only reads English, and it always picks one of {len(areas)} areas, even if none of them fits.
- About a quarter of its mistakes are made with high confidence, so the unsure warning does not catch them.
- **Finance and economy** is involved in more mistakes than any other area, because questions about money come up everywhere.
- Some questions really fit two areas. In many mistakes the right area is the second guess, so check all three.
""")
st.link_button("Dataset on Hugging Face", "https://huggingface.co/datasets/kadeepa/sri-lanka-parliamentary-questions",
               icon=":material/open_in_new:")
