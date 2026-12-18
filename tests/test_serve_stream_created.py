"""/api/stream must emit an integer unix ``created`` like OpenAI chunks."""

import json

import pytest

serve = pytest.importorskip("npcpy.serve")


@pytest.mark.parametrize("llm_output", ["hello", {"output": "hello", "messages": []}])
def test_stream_text_fallback_created_is_unix_timestamp(monkeypatch, tmp_path, llm_output):
    def fake_llm(*args, **kwargs):
        if isinstance(llm_output, dict):
            return {"output": llm_output["output"], "messages": []}
        return {"output": llm_output, "messages": []}

    monkeypatch.setattr(serve, "get_llm_response", fake_llm)
    client = serve.app.test_client()
    resp = client.post("/api/stream", json={
        "commandstr": "hi",
        "conversationId": "conv-created-test",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "currentPath": str(tmp_path),
        "extractMemories": False,
    })
    body = resp.get_data(as_text=True)
    created = [
        json.loads(line[6:])["created"]
        for line in body.splitlines()
        if line.startswith("data: ") and line[6:].startswith("{") and '"created"' in line
    ]
    assert created, body[:500]
    assert all(isinstance(c, int) and c > 1_600_000_000 for c in created), created
