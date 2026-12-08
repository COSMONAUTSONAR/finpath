"""Tests for the AI-text number checker, templates and glossary search."""
import pathlib
from src.llm_explainer import check_numbers, template_explanation, explain, _text_ok, flesch
from src.retrieval_qa import load_glossary, build_index, retrieve, answer

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
GOAL = {"name": "Holiday", "years": 2, "target_today": 200000, "future_cost": 216320, "sip_needed": 6238,
        "sip_available": 8110, "prob": 1.0, "verdict": "Realistic", "alloc": {"equity": 0.0}, "fixes": {}}
FACTS = {"as_of": "2026-12-01", "inflation": 0.04, "real_fd_rate": 0.024, "regime": "Growth", "goals": [GOAL]}
CTX = {"goal": {"cost": 216320, "chance_percent": 100, "verdict": "Realistic"}}


def fake_llm(reply):
    return lambda msgs, **kw: [{"generated_text": [{"content": reply}]}]


def test_accepts_numbers_that_exist():
    assert check_numbers("It costs Rs 216,320 and the chance is 100%.", FACTS)[0]


def test_rejects_invented_numbers():
    ok, bad = check_numbers("The chance is 99% and it costs 12345.", FACTS)
    assert not ok and 12345.0 in bad


def test_text_ok_rejects_dollar_sign():
    assert not _text_ok("You need $216,320. Realistic.", CTX, GOAL)


def test_text_ok_needs_verdict_word():
    assert not _text_ok("Your cost is 216,320 rupees.", CTX, GOAL)


def test_bad_llm_text_falls_back_to_template():
    text, src = explain(FACTS, fake_llm("You must save $999,999 per year."))
    assert src == "llm-rejected" and "999,999" not in text


def test_good_llm_text_is_accepted():
    good = "Your holiday costs about Rs 216,320 in 2 years. It looks Realistic, with a 100% chance."
    assert explain(FACTS, fake_llm(good))[1] == "llm"


def test_no_llm_uses_template():
    text, src = explain(FACTS, None)
    assert src == "template" and "Holiday" in text and "$" not in text


def test_template_is_easy_to_read():
    assert flesch(template_explanation(FACTS)) > 30


def test_glossary_has_16_concepts_with_all_fields():
    g = load_glossary(DATA / "glossary.json")
    assert len(g) == 16
    assert all({"meaning", "example", "now"} <= set(v) for v in g.values())


def test_retrieval_finds_inflation_and_refuses_off_topic():
    idx = build_index(load_glossary(DATA / "glossary.json"))
    assert retrieve(idx, "what is inflation?")[0][0] == "inflation"
    assert answer("who will win the cricket match", idx)[1] == "refused"
