"""Tests for the hosted decision providers via the flat npcpy.gen.decision API.

No client object: ``decision_choice`` / ``decision_noul`` / ``decision_score`` /
``decision_predict`` / ``decision_route`` take provider/model/api_key directly
and dispatch internally.
"""

import pytest

from npcpy.gen.decision import (
    DecisionError,
    decision_choice,
    decision_noul,
    decision_predict,
    decision_route,
    decision_score,
)

from tests.decisions_mock import MockDecisionsHandler


TICKET = {"ticket": "I was charged twice. Please refund the extra payment."}
QUEUE_CRITERIA = {
    "billing": "Payments and refunds",
    "technical": "Bugs and integrations",
}
QUESTIONS = [
    {
        "name": "team",
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": QUEUE_CRITERIA,
    },
    {
        "name": "refund",
        "type": "noul",
        "instructions": "Does the customer explicitly ask for a refund?",
    },
    {
        "name": "urgency",
        "type": "score",
        "instructions": "How urgent is this ticket?",
        "criteria": ["Routine", "Soon", "Urgent"],
    },
]


def test_decision_choice_against_hosted_provider(mock_decisions):
    result = decision_choice(
        TICKET,
        instructions="Which team should handle this ticket?",
        criteria=QUEUE_CRITERIA,
        provider="openai",
        model="gpt-6-luna",
        api_key="test-key",
        api_url=mock_decisions,
    )
    assert result["choice"] in QUEUE_CRITERIA
    assert isinstance(result["confidence"], float)


def test_decision_noul_against_hosted_provider(mock_decisions):
    result = decision_noul(
        TICKET,
        instructions="Does the customer explicitly ask for a refund?",
        provider="openai",
        model="gpt-6-luna",
        api_key="test-key",
        api_url=mock_decisions,
    )
    assert 0.0 <= result["noul"] <= 1.0


def test_decision_score_against_hosted_provider(mock_decisions):
    result = decision_score(
        TICKET,
        instructions="How urgent is this ticket?",
        criteria=["Routine", "Soon", "Urgent"],
        provider="openai",
        model="gpt-6-luna",
        api_key="test-key",
        api_url=mock_decisions,
    )
    assert 0.0 <= result["score"] <= 2.0


def test_decision_predict_against_hosted_provider(mock_decisions):
    result = decision_predict(
        TICKET,
        QUESTIONS,
        provider="openai",
        model="gpt-6-luna",
        api_key="test-key",
        api_url=mock_decisions,
    )
    assert set(result["answers"]) == {"team", "refund", "urgency"}


def test_decision_route_against_hosted_provider(mock_decisions):
    tiers = ["billing", "technical"]
    result = decision_route(
        TICKET,
        instructions="Which team should handle this ticket?",
        tiers=tiers,
        criteria=QUEUE_CRITERIA,
        provider="openai",
        model="gpt-6-luna",
        api_key="test-key",
        api_url=mock_decisions,
    )
    assert result["tier"] in tiers
    assert isinstance(result["confidence"], float)


def test_missing_api_key_raises(monkeypatch):
    for env_name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "PERPLEXITY_API_KEY"):
        monkeypatch.delenv(env_name, raising=False)
    with pytest.raises(DecisionError):
        decision_choice(
            TICKET,
            instructions="Which team?",
            criteria=QUEUE_CRITERIA,
            provider="openai",
            model="gpt-6-luna",
        )
