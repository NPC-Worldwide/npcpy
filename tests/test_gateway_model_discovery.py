"""Offline checks for the shared OpenAI-compatible model list protocol."""

from unittest.mock import Mock

import pytest

from npcpy import npc_sysenv


@pytest.fixture(
    params=[
        npc_sysenv.fetch_trustedrouter_models,
        npc_sysenv.fetch_llmtr_models,
        npc_sysenv.fetch_morse_models,
        npc_sysenv.fetch_nodecode_models,
    ]
)
def fetch(request):
    return request.param


@pytest.fixture
def get(monkeypatch):
    get = Mock()
    monkeypatch.setattr(npc_sysenv.requests, "get", get)
    return get


@pytest.mark.parametrize(
    "suffix",
    ["/", "/models///", "/models?api-version=1", "?api-version=1", "?folder=team/"],
)
def test_model_list_url_and_ids(fetch, get, suffix):
    get.return_value.json.return_value = {
        "data": [{"id": "a/b"}, {}, None, {"id": "a/b"}, {"id": "c"}]
    }
    base = "https://gateway.example/tenant/v1"
    assert fetch(api_url=base + suffix, api_key="test", timeout=2) == ["a/b", "c"]
    query = suffix[suffix.index("?") :] if "?" in suffix else ""
    get.assert_called_once_with(
        f"{base}/models{query}", headers={"Authorization": "Bearer test"}, timeout=2
    )


def test_model_list_error_takes_precedence_over_data(fetch, get):
    get.return_value.json.return_value = {
        "error": {"message": "invalid credentials: sensitive"},
        "data": [{"id": "stale"}],
    }
    with pytest.raises(ValueError, match="error") as exc:
        fetch(api_key="test")
    assert "sensitive" not in str(exc.value)


@pytest.mark.parametrize("payload", [[], {}, {"data": "bad"}, {"data": None}])
def test_malformed_list_is_not_an_empty_catalog(fetch, get, payload):
    get.return_value.json.return_value = payload
    with pytest.raises(ValueError, match="data"):
        fetch(api_key="test")


def test_empty_model_list_is_valid(fetch, get):
    get.return_value.json.return_value = {"error": None, "data": []}
    assert fetch(api_key="test") == []


def test_trustedrouter_keeps_its_visibility_filter(get):
    get.return_value.json.return_value = {
        "data": [
            {"id": "internal", "internal_only": True},
            {"id": "hidden", "trustedrouter": {"configuration_hidden": True}},
            {"id": "embedding", "trustedrouter": {"supports_chat": False}},
            {"id": "public"},
        ]
    }
    assert npc_sysenv.fetch_trustedrouter_models(api_key="test") == ["public"]
