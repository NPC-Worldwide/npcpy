import json
from unittest.mock import patch

from npcpy.ft import system1


def test_choice_handles_null_fields_in_dict():
    fake_resp = {
        "response": {
            "choice": None,
            "probabilities": None,
            "confidence": None,
        }
    }
    with patch("npcpy.llm_funcs.get_llm_response", return_value=fake_resp):
        res = system1.choice("state", "pick one", {"a": "opt a", "b": "opt b"})
    assert res.choice == ""
    assert res.probabilities == {}
    assert res.confidence == 0.0


def test_choice_handles_null_probability_entry_and_numeric_string():
    fake_resp = {
        "response": {
            "choice": "a",
            "probabilities": {"a": "0.8", "b": None},
            "confidence": "0.8",
        }
    }
    with patch("npcpy.llm_funcs.get_llm_response", return_value=fake_resp):
        res = system1.choice("state", "pick one", {"a": "opt a", "b": "opt b"})
    assert res.choice == "a"
    assert res.probabilities == {"a": 0.8}
    assert res.confidence == 0.8


def test_noul_handles_null_and_string_values():
    with patch("npcpy.llm_funcs.get_llm_response", return_value={"response": {"noul": None}}):
        res = system1.noul("state", "is true?")
    assert res.noul == 0.5

    with patch("npcpy.llm_funcs.get_llm_response", return_value={"response": {"noul": "1.5"}}):
        res = system1.noul("state", "is true?")
    assert res.noul == 1.0


def test_score_handles_null_fields_in_dict_and_json_string():
    fake_resp = {
        "response": {
            "score": None,
            "probabilities": None,
            "confidence": None,
        }
    }
    with patch("npcpy.llm_funcs.get_llm_response", return_value=fake_resp):
        res = system1.score("state", "rate it", ["low", "high"])
    assert res.score == 0.0
    assert res.probabilities == {}
    assert res.confidence == 0.0

    json_resp = {
        "response": json.dumps({"score": None, "probabilities": {"0": 0.4, "1": None}, "confidence": None})
    }
    with patch("npcpy.llm_funcs.get_llm_response", return_value=json_resp):
        res = system1.score("state", "rate it", ["low", "high"])
    assert res.score == 0.0
    assert res.probabilities == {"0": 0.4}
    assert res.confidence == 0.0


def test_predict_handles_null_fields_across_question_types():
    responses = [
        {"response": {"choice": None, "probabilities": None, "confidence": None}},
        {"response": {"noul": None}},
        {"response": {"score": None, "probabilities": None, "confidence": None}},
    ]
    questions = {
        "q_choice": {"type": "choice", "instructions": "pick", "criteria": {"a": "A"}},
        "q_noul": {"type": "noul", "instructions": "true?"},
        "q_score": {"type": "score", "instructions": "rate", "criteria": ["low", "high"]},
    }
    with patch("npcpy.llm_funcs.get_llm_response", side_effect=responses):
        res = system1.predict("state", questions)
    assert res.answers["q_choice"].choice == ""
    assert res.answers["q_choice"].confidence == 0.0
    assert res.answers["q_noul"].noul == 0.5
    assert res.answers["q_score"].score == 0.0
