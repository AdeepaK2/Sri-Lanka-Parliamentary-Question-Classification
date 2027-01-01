"""Short checks of the app. Run from the project folder: python -m pytest ui/test_app.py"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

UI = Path(__file__).resolve().parent
sys.path.insert(0, str(UI.parent))


def open_app():
    app = AppTest.from_file(str(UI / "app.py"), default_timeout=60).run()
    assert not app.exception
    return app


def ask(text):
    app = open_app()
    app.text_area(key="question").set_value(text)
    next(b for b in app.button if b.label == "Find ministry area").click()
    app.run()
    assert not app.exception
    return app


def test_school_question_is_education():
    app = ask("How many schools in Kandy do not have a science teacher?")
    assert app.subheader[0].value == "Most likely area: Education"
    assert not app.warning


def test_unclear_example_shows_warning():
    app = open_app()
    next(b for b in app.button if b.label == "Unclear").click().run()
    assert not app.exception
    assert "unsure" in app.warning[0].value


@pytest.mark.parametrize("text", ["", "පාසල් කීයක් තිබේද?"])
def test_text_the_model_cannot_read_shows_hint(text):
    app = ask(text)
    assert "English" in app.info[0].value
    assert not app.subheader


def test_html_in_a_question_is_shown_as_text():
    app = ask("<b>How many schools</b> need a teacher?")
    shown = app.get("html")[0].proto.body
    assert "&lt;b&gt;" in shown and "<b>" not in shown


def test_model_page_opens():
    app = open_app().switch_page("model_page.py").run()
    assert not app.exception
    assert app.title[0].value == "About the model"
    assert len(app.metric) == 4
