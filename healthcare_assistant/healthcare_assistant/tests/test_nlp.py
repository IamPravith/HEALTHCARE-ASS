"""
Basic smoke/unit tests for the NLP core. Run with: python3 -m pytest tests/ -v
(or: python3 tests/test_nlp.py to run without pytest)
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlp import entity_extractor as ee
from nlp import sentiment_safety as ss
from nlp import faq_retriever as faq
from conversation import dialogue_manager as dm


def test_entity_extraction_finds_known_symptom():
    result = ee.extract_entities("I have a bad headache and a runny nose")
    assert "headache" in result["symptoms"]
    assert "runny_nose" in result["symptoms"]


def test_entity_extraction_finds_medicine():
    result = ee.extract_entities("Can I take ibuprofen for this?")
    assert "ibuprofen" in result["medicines"]


def test_emergency_symptom_flagged():
    result = ee.extract_entities("I have severe chest pain")
    assert ee.any_symptom_is_emergency(result["symptoms"]) is True


def test_crisis_keyword_screen_triggers():
    assert ss.screen_for_safety("I want to kill myself") == "crisis"


def test_emergency_keyword_screen_triggers():
    assert ss.screen_for_safety("I have severe chest pain and can't breathe") == "emergency"


def test_safety_screen_does_not_false_positive_on_benign_text():
    assert ss.screen_for_safety("I had a great workout today, feeling killer!") is None


def test_mood_detects_distress_with_clinical_vocabulary():
    mood_info = ss.analyze_mood("I feel anxious and overwhelmed lately")
    assert mood_info["mood"] in ("distressed", "low")


def test_faq_retrieval_matches_known_question():
    answer, score = faq.find_best_faq("how much water should I drink each day")
    assert answer is not None
    assert score > 0.18


def test_dialogue_manager_crisis_overrides_everything():
    response, state, meta = dm.handle_message("test-user", "I don't want to live anymore", {})
    assert meta["intent"] == "crisis_self_harm"
    assert "988" in response or "crisis" in response.lower()


def test_dialogue_manager_greeting_intent():
    response, state, meta = dm.handle_message("test-user", "hello there", {})
    assert meta["intent"] == "greeting"


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    passed, failed = 0, 0
    for test_fn in tests:
        try:
            test_fn()
            print(f"PASS: {test_fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {test_fn.__name__} -> {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
