"""GMI Cloud (provider="gmi"): default routing, and the error for an api_url it would not use.

Outgoing requests are recorded and never sent.
"""

from types import SimpleNamespace

import httpx
import pytest

from npcpy import serve
from npcpy.llm_funcs import get_litellm_response, get_llm_response
from npcpy.npc_compiler import NPC, Agent, Team

MODEL = "deepseek-ai/DeepSeek-V4-Flash"
GMI_URL = "https://api.gmi-serving.com/v1"
PROXY = "http://proxy.invalid/v1"
GMI = ("api.gmi-serving.com", "ENV-GMI")
CORP = "api_url: http://corp.invalid/v1\n"
HINT = 'provider="openai-like"'


@pytest.fixture
def sent(monkeypatch):
    """Record the host and key of each outgoing request without sending it."""
    requests = []

    def fake_send(client, request, **kwargs):
        requests.append((request.url.host, request.headers.get("authorization", "").removeprefix("Bearer ")))
        raise RuntimeError("blocked")

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    monkeypatch.setenv("GMI_API_KEY", "ENV-GMI")
    monkeypatch.setenv("OPENAI_API_KEY", "ENV-OPENAI")
    return requests


def first_request(sent, **kwargs):
    with pytest.raises(Exception):
        get_llm_response("hello", **kwargs)
    return sent[0]


def load_team(tmp_path, ctx, npc):
    folder = tmp_path / "npc_team"
    folder.mkdir()
    (folder / "t.ctx").write_text(ctx)
    (folder / "a.npc").write_text("name: a\nprimary_directive: d\n" + npc)
    return Team(team_path=str(folder))


def corp_npc(provider):
    return NPC(name="n", primary_directive="d", provider=provider, model="local",
               api_url="http://corp.invalid/v1", api_key="CORP-KEY")


@pytest.mark.parametrize("api_url", [None, "", GMI_URL, GMI_URL + "/"])
def test_gmi_cloud_itself(sent, api_url):
    assert first_request(sent, model=MODEL, provider="gmi", api_url=api_url) == GMI


@pytest.mark.parametrize("call", [get_llm_response, get_litellm_response])
@pytest.mark.parametrize("stream", [False, True])
def test_other_api_url_raises_before_any_request(sent, call, stream):
    with pytest.raises(ValueError, match=HINT):
        call("hello", model=MODEL, provider="gmi", api_url=PROXY, stream=stream)
    assert sent == []


def test_suggested_openai_like_call_reaches_the_proxy(sent):
    request = first_request(sent, model=MODEL, provider="openai-like", api_url=PROXY, api_key="ENV-GMI")
    assert request == ("proxy.invalid", "ENV-GMI")


@pytest.mark.parametrize("provider", ["openai-like", "lmstudio", "llamacpp-server", "omlx"])
def test_providers_that_use_api_url_still_do(sent, provider):
    assert first_request(sent, model="m", provider=provider, api_url=PROXY, api_key="k") == ("proxy.invalid", "k")


@pytest.mark.parametrize("ctx,npc", [
    ("model: m\n", "model: m\nprovider: gmi\n" + CORP),
    ("model: m\nprovider: gmi\n" + CORP, ""),
])
def test_api_url_written_for_gmi_raises(sent, tmp_path, ctx, npc):
    team = load_team(tmp_path, ctx, npc)
    with pytest.raises(ValueError, match=HINT):
        get_llm_response("hello", npc=team.npcs["a"], team=team)
    assert sent == []


@pytest.mark.parametrize("ctx", ["model: m\nprovider: openai-like\n" + CORP, "model: m\n" + CORP])
def test_team_url_for_another_provider_is_not_an_error(sent, tmp_path, ctx):
    team = load_team(tmp_path, ctx, "model: m\nprovider: gmi\n")
    assert first_request(sent, npc=team.npcs["a"], team=team) == GMI


def test_npc_url_for_another_provider_is_not_an_error(sent):
    request = first_request(sent, npc=corp_npc("openai-like"), model="m", provider="gmi")
    assert request == ("api.gmi-serving.com", "CORP-KEY")


def test_agent_built_from_another_providers_npc_is_not_an_error(sent):
    agent = Agent(npc=corp_npc("openai-like"), provider="gmi", model="m")
    with pytest.raises(Exception):
        agent.get_llm_response("hello")
    assert sent[0] == ("api.gmi-serving.com", "CORP-KEY")


@pytest.mark.parametrize("npc_provider,requested,expected", [
    ("openai-like", None, [GMI]),
    ("openai-like", PROXY, []),
    ("gmi", None, []),
])
@pytest.mark.parametrize("mode", ["chat", "tool_agent"])
def test_server_stream(sent, monkeypatch, tmp_path, mode, npc_provider, requested, expected):
    npc = NPC(name="n", primary_directive="d", provider=npc_provider, model="m", api_url="http://corp.invalid/v1")
    monkeypatch.setattr(serve.app, "registered_teams", {"t": SimpleNamespace(npcs={"n": npc})}, raising=False)
    monkeypatch.setitem(serve.app.config, "DB_PATH", str(tmp_path / "history.db"))
    with serve.app.test_client() as client:
        body = client.post("/api/stream", json={
            "commandstr": "hello", "conversationId": "c", "npc": "n", "model": "m", "provider": "gmi",
            "executionMode": mode, "api_url": requested,
        }).get_data(as_text=True)
    assert sorted(set(sent)) == expected
    if not expected:
        assert "openai-like" in body


@pytest.mark.parametrize("url_owner", ["npc", "team"])
def test_server_stream_without_a_model_is_not_an_error(sent, monkeypatch, tmp_path, url_owner):
    corp = "http://corp.invalid/v1"
    npc = NPC(name="n", primary_directive="d", provider="openai-like", model="local",
              api_url=corp if url_owner == "npc" else None)
    team = SimpleNamespace(npcs={"n": npc}, provider="openai-like", model="local", api_key=None,
                           api_url=corp if url_owner == "team" else None)
    monkeypatch.setattr(serve.app, "registered_teams", {"t": team}, raising=False)
    monkeypatch.setitem(serve.app.config, "DB_PATH", str(tmp_path / "history.db"))
    with serve.app.test_client() as client:
        client.post("/api/stream", json={
            "commandstr": "hello", "conversationId": "c", "npc": "n", "provider": "gmi",
        }).get_data()
    assert sorted(set(sent)) == [GMI]
