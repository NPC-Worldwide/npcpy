from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import npcpy.gen.response as resp_mod


def _make_chunk(text):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))],
        usage=None,
    )


def test_stream_mid_error_not_swallowed_when_raw_cost_present(monkeypatch):
    """A mid-stream error must propagate even when raw_provider_usage has a cost."""
    def failing_stream():
        yield _make_chunk("partial")
        raise RuntimeError("upstream stream reset")

    def fake_snoop(resp, bucket):
        bucket["cost"] = 0.0025
        bucket["prompt_tokens"] = 10
        bucket["completion_tokens"] = 5

    monkeypatch.setattr(resp_mod, "completion", Mock(return_value=failing_stream()))
    monkeypatch.setattr(resp_mod, "_attach_raw_usage_snoop", fake_snoop)

    result = resp_mod.get_litellm_response(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    seen = []
    with pytest.raises(RuntimeError, match="upstream stream reset"):
        for item in result["response"]:
            seen.append(item)

    assert len(seen) == 1
    assert not any(isinstance(x, dict) and x.get("type") == "usage" for x in seen)


def test_stream_mid_error_does_not_yield_synthetic_usage(monkeypatch):
    """A mid-stream error must not emit a synthetic usage event before propagating."""
    def failing_stream():
        yield _make_chunk("partial")
        raise ConnectionError("socket dropped")

    monkeypatch.setattr(resp_mod, "completion", Mock(return_value=failing_stream()))
    monkeypatch.setattr(resp_mod, "_attach_raw_usage_snoop", lambda resp, bucket: None)
    monkeypatch.setattr(
        resp_mod.litellm,
        "stream_chunk_builder",
        Mock(
            return_value=SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4)
            )
        ),
    )

    result = resp_mod.get_litellm_response(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    seen = []
    with pytest.raises(ConnectionError, match="socket dropped"):
        for item in result["response"]:
            seen.append(item)

    assert len(seen) == 1
    assert not any(isinstance(x, dict) and x.get("type") == "usage" for x in seen)


def test_stream_normal_completion_still_yields_synthetic_usage(monkeypatch):
    """Normal stream completion still yields the synthetic usage event."""
    def ok_stream():
        yield _make_chunk("hello")

    def fake_snoop(resp, bucket):
        bucket["cost"] = 0.001
        bucket["prompt_tokens"] = 8
        bucket["completion_tokens"] = 3

    monkeypatch.setattr(resp_mod, "completion", Mock(return_value=ok_stream()))
    monkeypatch.setattr(resp_mod, "_attach_raw_usage_snoop", fake_snoop)

    result = resp_mod.get_litellm_response(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    items = list(result["response"])
    assert len(items) == 2
    assert items[1] == {
        "type": "usage",
        "input_tokens": 8,
        "output_tokens": 3,
        "cost": 0.001,
    }


def test_stream_early_close_exits_cleanly_without_usage(monkeypatch):
    """Closing the generator early does not raise or yield synthetic usage."""
    def ok_stream():
        yield _make_chunk("first")
        yield _make_chunk("second")

    monkeypatch.setattr(resp_mod, "completion", Mock(return_value=ok_stream()))
    monkeypatch.setattr(resp_mod, "_attach_raw_usage_snoop", lambda resp, bucket: None)

    result = resp_mod.get_litellm_response(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-test",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    gen = result["response"]
    first = next(gen)
    assert first.choices[0].delta.content == "first"
    gen.close()
