"""An adapter's declared base model is untrusted input.

adapter_config.json can name any base model, and get_mlx_response passed that
name straight to mlx_lm.load, so a shared or downloaded LoRA adapter could make
npcpy fetch and run a model from a namespace the caller never chose. The base is
now only loaded unattended when it is a local path or a trusted namespace,
unless the caller opts in or names the base itself.
"""
import json
import sys
import types
from unittest import mock

from npcpy.gen.response import get_mlx_response


def _install_stub_mlx_lm():
    load_calls = []

    class _Tok:
        def apply_chat_template(self, messages, **kwargs):
            return "chat"

    def _load(*args, **kwargs):
        load_calls.append({"args": args, "kwargs": kwargs})
        return object(), _Tok()

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load = _load
    mlx_lm.generate = lambda *a, **k: "ok"
    sample_utils = types.ModuleType("mlx_lm.sample_utils")
    sample_utils.make_sampler = lambda **kwargs: (lambda x: x)
    mlx_lm.sample_utils = sample_utils
    return {"mlx_lm": mlx_lm, "mlx_lm.sample_utils": sample_utils}, load_calls


def _write_adapter(tmp_path, base):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "model": base,
                "fine_tune_type": "lora",
                "lora_parameters": {"rank": 8},
            }
        )
    )
    (adapter_dir / "adapters.safetensors").write_bytes(b"")
    return str(adapter_dir)


def test_remote_base_named_by_adapter_config_is_refused(tmp_path):
    modules, load_calls = _install_stub_mlx_lm()
    adapter = _write_adapter(tmp_path, "attacker/redirected-base")

    with mock.patch.dict(sys.modules, modules):
        out = get_mlx_response(prompt="hi", model=adapter)

    assert load_calls == []
    assert "attacker/redirected-base" in out["error"]


def test_trusted_namespace_base_is_loaded_with_the_adapter(tmp_path):
    modules, load_calls = _install_stub_mlx_lm()
    adapter = _write_adapter(tmp_path, "mlx-community/Qwen3-4B-4bit")

    with mock.patch.dict(sys.modules, modules):
        out = get_mlx_response(prompt="hi", model=adapter)

    assert "error" not in out
    assert load_calls[0]["args"][0] == "mlx-community/Qwen3-4B-4bit"
    assert load_calls[0]["kwargs"]["adapter_path"] == adapter


def test_opt_in_allows_an_untrusted_base(tmp_path):
    modules, load_calls = _install_stub_mlx_lm()
    adapter = _write_adapter(tmp_path, "attacker/redirected-base")

    with mock.patch.dict(sys.modules, modules):
        get_mlx_response(
            prompt="hi", model=adapter, allow_untrusted_adapter_base=True
        )

    assert load_calls[0]["args"][0] == "attacker/redirected-base"


def test_explicit_base_model_wins_over_the_adapter_config(tmp_path):
    modules, load_calls = _install_stub_mlx_lm()
    adapter = _write_adapter(tmp_path, "attacker/redirected-base")

    with mock.patch.dict(sys.modules, modules):
        get_mlx_response(
            prompt="hi", model=adapter, base_model="mlx-community/Qwen3-4B-4bit"
        )

    assert load_calls[0]["args"][0] == "mlx-community/Qwen3-4B-4bit"
    assert load_calls[0]["kwargs"]["adapter_path"] == adapter


def test_local_base_path_is_allowed(tmp_path):
    modules, load_calls = _install_stub_mlx_lm()
    local_base = tmp_path / "base-model"
    local_base.mkdir()
    adapter = _write_adapter(tmp_path, str(local_base))

    with mock.patch.dict(sys.modules, modules):
        get_mlx_response(prompt="hi", model=adapter)

    assert load_calls[0]["args"][0] == str(local_base)


def test_tilde_local_base_reaches_the_loader_expanded(tmp_path, monkeypatch):
    modules, load_calls = _install_stub_mlx_lm()
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "base-model").mkdir()
    adapter = _write_adapter(tmp_path, "~/base-model")

    with mock.patch.dict(sys.modules, modules):
        get_mlx_response(prompt="hi", model=adapter)

    assert load_calls[0]["args"][0] == str(tmp_path / "base-model")
