"""The /api/ollama/tool_models endpoint must list models for both ollama client shapes."""

import ollama
import pytest

from npcpy.serve import app


@pytest.mark.parametrize(
    "listing",
    [
        ollama.ListResponse(models=[ollama.ListResponse.Model(model="qwen3:8b")]),
        {"models": [{"model": "qwen3:8b"}]},
        {"models": [{"name": "qwen3:8b"}]},
    ],
    ids=["list-response", "dict-model", "dict-name"],
)
def test_tool_models_lists_installed_models(monkeypatch, listing):
    monkeypatch.setattr(ollama, "list", lambda: listing)

    response = app.test_client().get("/api/ollama/tool_models")

    assert response.get_json() == {"models": ["qwen3:8b"], "error": None}
