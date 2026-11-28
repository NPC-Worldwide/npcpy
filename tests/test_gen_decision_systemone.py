"""Integration tests: npcpy.gen.decision driven by the Ollama System One backend.

The flat helpers are the whole surface -- there is no client object to build, so
each test just passes provider/model/api_url to the function it exercises.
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

from tests.ollama_mock import MockOllamaHandler


TICKET = {"ticket": "I was charged twice. Please refund the extra payment."}
QUEUE_CRITERIA = {
    "billing": "Payments and refunds",
    "technical": "Bugs and integrations",
    "other": "None of the above",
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


def test_decision_predict_against_ollama(mock_ollama):
    result = decision_predict(
        TICKET,
        QUESTIONS,
        provider="ollama",
        model="nimble",
        api_url=mock_ollama,
    )
    assert set(result["answers"]) == {"team", "refund", "urgency"}
    assert result["answers"]["team"]["choice"] == "billing"
    assert result["answers"]["urgency"]["legend"]["2"] == "Urgent"

    # One request per question: the flat API has no batch endpoint.
    posts = [r for r in MockOllamaHandler.requests_seen if r["path"] == "/v1/systemone"]
    assert len(posts) == len(QUESTIONS)


def test_decision_helpers_with_ollama_backend(mock_ollama):
    chosen = decision_choice(
        TICKET,
        instructions="Which team should handle this ticket?",
        criteria=QUEUE_CRITERIA,
        provider="ollama",
        model="nimble",
        api_url=mock_ollama,
    )
    assert chosen["choice"] == "billing"

    noul_result = decision_noul(
        TICKET,
        instructions="Does the customer explicitly ask for a refund?",
        provider="ollama",
        model="nimble",
        api_url=mock_ollama,
    )
    assert noul_result["noul"] == pytest.approx(0.997)

    score_result = decision_score(
        TICKET,
        instructions="How urgent is this ticket?",
        criteria=["Routine", "Soon", "Urgent"],
        provider="ollama",
        model="nimble",
        api_url=mock_ollama,
    )
    assert score_result["score"] == pytest.approx(0.815)


def test_model_and_url_from_env(mock_ollama, monkeypatch):
    """The Ollama client reads its own model/base-URL env vars."""
    monkeypatch.setenv("NPCPY_SYSTEM1_OLLAMA_MODEL", "nimble")
    monkeypatch.setenv("NPCPY_OLLAMA_BASE_URL", mock_ollama)
    result = decision_choice(
        TICKET,
        instructions="Which team should handle this ticket?",
        criteria=QUEUE_CRITERIA,
        provider="ollama",
    )
    assert result["choice"] == "billing"


def test_decision_route_uses_ollama_directly(mock_ollama):
    tiers = ["self_service", "agent", "engineering"]
    criteria = {
        "self_service": "user can resolve with docs",
        "agent": "needs a human",
        "engineering": "requires a code fix",
    }
    result = decision_route(
        TICKET,
        instructions="Which team should handle this ticket?",
        tiers=tiers,
        criteria=criteria,
        provider="ollama",
        model="nimble",
        api_url=mock_ollama,
    )
    assert result["tier"] in tiers
    assert result["tiers"] == tiers
    assert isinstance(result["confidence"], float)
    assert result["probabilities"]


def test_decision_route_threshold_falls_back_to_last_tier(mock_ollama):
    tiers = ["tier_a", "tier_b"]
    result = decision_route(
        TICKET,
        instructions="Pick a tier.",
        tiers=tiers,
        threshold=0.999,  # mock confidence is 0.8906
        provider="ollama",
        model="nimble",
        api_url=mock_ollama,
    )
    assert result["tier"] == "tier_b"


def test_unknown_provider_raises():
    """An unsupported provider surfaces as a DecisionError, not a silent fallback."""
    with pytest.raises(DecisionError):
        decision_noul(
            TICKET,
            instructions="Which team?",
            provider="quantum",
            model="whatever",
            api_url="http://127.0.0.1:1",
        )


def test_ollama_unavailable_surfaces_clear_error():
    """A dead Ollama server raises DecisionError naming the failure."""
    with pytest.raises(DecisionError, match="Ollama decision call failed"):
        decision_choice(
            TICKET,
            instructions="Which team?",
            criteria=QUEUE_CRITERIA,
            provider="ollama",
            model="nimble",
            api_url="http://127.0.0.1:59998",
        )
