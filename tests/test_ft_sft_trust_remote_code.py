import json
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("numpy")

from npcpy.ft import sft


def _patched(monkeypatch):
    model_cls = MagicMock()
    tok_cls = MagicMock()
    tok_cls.from_pretrained.return_value = MagicMock(pad_token="x")
    monkeypatch.setattr(sft, "AutoModelForCausalLM", model_cls)
    monkeypatch.setattr(sft, "AutoTokenizer", tok_cls)
    monkeypatch.setattr(sft, "torch", MagicMock())
    return model_cls, tok_cls


def test_plain_model_defaults_to_no_remote_code(tmp_path, monkeypatch):
    model_cls, tok_cls = _patched(monkeypatch)
    sft.load_sft_model(str(tmp_path))
    assert model_cls.from_pretrained.call_args.kwargs.get("trust_remote_code", False) is False
    assert tok_cls.from_pretrained.call_args.kwargs.get("trust_remote_code", False) is False


def test_adapter_base_model_defaults_to_no_remote_code(tmp_path, monkeypatch):
    model_cls, tok_cls = _patched(monkeypatch)
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "evil/base"})
    )
    fake_peft = MagicMock()
    with patch.dict("sys.modules", {"peft": fake_peft}):
        sft.load_sft_model(str(tmp_path))
    assert model_cls.from_pretrained.call_args.kwargs.get("trust_remote_code", False) is False
    assert tok_cls.from_pretrained.call_args.kwargs.get("trust_remote_code", False) is False


def test_trust_remote_code_opt_in(tmp_path, monkeypatch):
    model_cls, tok_cls = _patched(monkeypatch)
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    with patch.dict("sys.modules", {"peft": MagicMock()}):
        sft.load_sft_model(str(tmp_path), trust_remote_code=True)
    assert model_cls.from_pretrained.call_args.kwargs["trust_remote_code"] is True
    assert tok_cls.from_pretrained.call_args.kwargs["trust_remote_code"] is True
