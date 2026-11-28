"""Tests for the local decision model path (npcpy.gen.decision).

These exercise the flat API: ``train_decision_model`` / ``load_decision_model``
produce a predictor, and ``decision_choice`` / ``decision_noul`` /
``decision_score`` / ``decision_predict`` consume it. There are no wrapper
classes to construct -- the module-level helpers are the whole surface.
"""

import json
import os
import shutil
import tempfile

import pytest

from npcpy.gen.decision import (
    DecisionError,
    decision_choice,
    decision_noul,
    decision_predict,
    decision_route,
    decision_score,
    load_decision_examples,
    load_decision_model,
    train_decision_model,
)


QUEUE_CRITERIA = {
    "billing": "refunds, charges, invoices",
    "technical": "bugs, errors, outages",
    "sales": "purchasing, upgrades",
}

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


SEVERITY = ["low", "medium", "high", "critical"]
TIERS = ["trivial", "standard", "complex"]


@pytest.fixture
def ticket_examples():
    """Example records in the dict shape train_decision_model expects.

    A local model trains one head per (type, criteria-set), and a request is
    routed to a head by matching its criteria. So every question a test asks
    must have training examples with exactly matching criteria.
    """
    examples = []

    # choice head: queue routing
    for ticket, answer in [
        ("I was charged twice, please refund.", "billing"),
        ("My invoice has the wrong amount.", "billing"),
        ("The API returns 500 on every request.", "technical"),
        ("The app crashes on startup.", "technical"),
        ("Can I upgrade my plan?", "sales"),
        ("What tiers do you offer?", "sales"),
    ]:
        examples.append({
            "state": {"ticket": ticket},
            "type": "choice",
            "instructions": "What queue should handle this ticket?",
            "criteria": QUEUE_CRITERIA,
            "answer": {"choice": answer},
            "name": "queue",
        })

    # choice head: model tier routing
    for query, answer in [
        ("What is the capital of Australia?", "trivial"),
        ("Convert 10km to miles.", "trivial"),
        ("Refactor this module and add tests.", "complex"),
        ("Rewrite the auth layer to use JWTs.", "complex"),
        ("Summarize this paragraph.", "standard"),
        ("Rename this variable everywhere.", "standard"),
    ]:
        examples.append({
            "state": {"query": query},
            "type": "choice",
            "instructions": "Which model tier should handle this query?",
            "criteria": {t: t for t in TIERS},
            "answer": {"choice": answer},
            "name": "tier",
        })

    # noul head: refund intent
    for ticket, answer in [
        ("I was charged twice, please refund.", 1.0),
        ("Give me my money back.", 1.0),
        ("The API returns 500 on every request.", 0.0),
        ("How do I change my password?", 0.0),
    ]:
        examples.append({
            "state": {"ticket": ticket},
            "type": "noul",
            "instructions": "Does the customer ask for a refund?",
            "answer": {"noul": answer},
            "name": "refund",
        })

    # score head: urgency
    for ticket, answer in [
        ("Production is down for every customer.", 3),
        ("Something is broken but there is a workaround.", 2),
        ("Minor cosmetic issue.", 1),
        ("Just a question about the roadmap.", 0),
    ]:
        examples.append({
            "state": {"ticket": ticket},
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": SEVERITY,
            "answer": {"score": answer},
            "name": "urgency",
        })

    return examples


@pytest.fixture
def trained_model(ticket_examples):
    tmpdir = tempfile.mkdtemp()
    path = train_decision_model(
        ticket_examples,
        output_dir=tmpdir,
        encoder_name=ENCODER,
        classifier="LogisticRegression",
    )
    try:
        yield path
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_train_returns_a_directory(ticket_examples):
    tmpdir = tempfile.mkdtemp()
    try:
        path = train_decision_model(
            ticket_examples,
            output_dir=tmpdir,
            encoder_name=ENCODER,
            classifier="LogisticRegression",
        )
        assert os.path.isdir(path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_load_returns_a_usable_predictor(trained_model):
    predictor = load_decision_model(trained_model)
    assert predictor is not None


def test_decision_choice_with_trained_model(trained_model):
    result = decision_choice(
        {"ticket": "The database is down and users cannot log in."},
        instructions="What queue should handle this ticket?",
        criteria=QUEUE_CRITERIA,
        model_path=trained_model,
    )
    assert result["choice"] in QUEUE_CRITERIA
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0


def test_decision_score_with_trained_model(trained_model):
    result = decision_score(
        {"ticket": "The database is down and users cannot log in."},
        instructions="How urgent is this ticket?",
        criteria=SEVERITY,
        model_path=trained_model,
    )
    assert 0.0 <= result["score"] <= 3.0
    assert isinstance(result["confidence"], float)


def test_decision_noul_with_trained_model(trained_model):
    result = decision_noul(
        {"ticket": "I was charged twice, please refund."},
        instructions="Does the customer ask for a refund?",
        model_path=trained_model,
    )
    assert 0.0 <= result["noul"] <= 1.0


def test_decision_predict_with_question_list(trained_model):
    questions = [
        {
            "name": "queue",
            "type": "choice",
            "instructions": "What queue should handle this ticket?",
            "criteria": QUEUE_CRITERIA,
        },
        {
            "name": "refund",
            "type": "noul",
            "instructions": "Does the customer ask for a refund?",
        },
        {
            "name": "urgency",
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": SEVERITY,
        },
    ]
    result = decision_predict(
        {"ticket": "Production is down, please refund my duplicate charge."},
        questions,
        model_path=trained_model,
    )
    assert set(result["answers"].keys()) == {"queue", "refund", "urgency"}


def test_decision_route_picks_a_tier(trained_model):
    result = decision_route(
        {"query": "What is the capital of Australia?"},
        instructions="Which model tier should handle this query?",
        tiers=TIERS,
        model_path=trained_model,
    )
    assert result["tier"] in TIERS
    assert isinstance(result["confidence"], float)
    assert result["tiers"] == TIERS


def test_decision_route_threshold_falls_back(trained_model):
    result = decision_route(
        {"query": "What is the capital of Australia?"},
        instructions="Which model tier should handle this query?",
        tiers=TIERS,
        threshold=0.9999,
        model_path=trained_model,
    )
    # Below the threshold the last tier wins by definition.
    assert result["tier"] == TIERS[-1]


def test_load_decision_examples_from_json():
    tmpdir = tempfile.mkdtemp()
    try:
        records = [
            {
                "state": {"ticket": "I was charged twice, please refund."},
                "type": "choice",
                "instructions": "What queue should handle this ticket?",
                "criteria": QUEUE_CRITERIA,
                "answer": {"choice": "billing"},
                "name": "queue",
            },
            {
                "state": {"ticket": "The API returns 500 on every request."},
                "type": "choice",
                "instructions": "What queue should handle this ticket?",
                "criteria": QUEUE_CRITERIA,
                "answer": {"choice": "technical"},
                "name": "queue",
            },
        ]
        json_path = os.path.join(tmpdir, "examples.json")
        with open(json_path, "w") as f:
            json.dump(records, f)

        # Returns plain dicts, ready to hand straight to train_decision_model.
        loaded = load_decision_examples(json_path)
        assert len(loaded) == 2
        assert loaded[0]["name"] == "queue"
        assert loaded[1]["answer"]["choice"] == "technical"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_model_path_from_env(trained_model, monkeypatch):
    monkeypatch.setenv("NPCPY_DECISION_MODEL", trained_model)
    result = decision_choice(
        {"ticket": "Please refund my duplicate charge."},
        instructions="What queue should handle this ticket?",
        criteria=QUEUE_CRITERIA,
    )
    assert result["choice"] in QUEUE_CRITERIA


def test_no_backend_configured_raises():
    """Without a model path, provider, or env config there is nothing to call."""
    with pytest.raises((DecisionError, ValueError)):
        decision_choice(
            {"ticket": "x"},
            instructions="Pick one.",
            criteria={"a": "a", "b": "b"},
        )
