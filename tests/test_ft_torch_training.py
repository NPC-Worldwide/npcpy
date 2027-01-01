"""Short training runs on a tiny random model, without any download."""
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("peft")
pytest.importorskip("trl")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from npcpy.ft import memory_trainer, rl, sft, usft


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    vocab = ["<eos>"] + sorted(byte_level.alphabet())
    bpe = Tokenizer(models.BPE({token: i for i, token in enumerate(vocab)}, []))
    bpe.pre_tokenizer = byte_level
    bpe.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe, eos_token="<eos>", pad_token="<eos>"
    )
    tokenizer.save_pretrained("tiny")

    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=512,
            bos_token_id=None,
            eos_token_id=0,
            pad_token_id=0,
        )
    ).save_pretrained("tiny")
    return "tiny"


def test_run_sft_saves_an_adapter(tiny_model):
    config = sft.SFTConfig(
        base_model_name=tiny_model, output_model_path="sft", num_train_epochs=1
    )

    path = sft.run_sft(["2+2", "3+3"], ["4", "6"], config)

    assert os.path.exists(os.path.join(path, "adapter_config.json"))


def test_run_usft_saves_an_adapter_and_applies_max_length(tiny_model, monkeypatch):
    lengths = []

    class RecordingTrainer(usft.SFTTrainer):
        def train(self, *args, **kwargs):
            lengths.extend(len(row["input_ids"]) for row in self.train_dataset)
            return super().train(*args, **kwargs)

    monkeypatch.setattr(usft, "SFTTrainer", RecordingTrainer)
    config = usft.USFTConfig(
        base_model_name=tiny_model,
        output_model_path="usft",
        num_train_epochs=1,
        max_length=16,
    )

    path = usft.run_usft(["a long line of text " * 5, "short"], config)

    assert os.path.exists(os.path.join(path, "adapter_config.json"))
    assert max(lengths) == 16


def test_train_with_dpo_saves_an_adapter(tiny_model):
    traces = [
        {"task_prompt": "2+2", "final_output": "4", "reward": 1.0},
        {"task_prompt": "2+2", "final_output": "5", "reward": 0.0},
    ]
    config = rl.RLConfig(
        base_model_name=tiny_model, adapter_path="dpo", num_train_epochs=1
    )

    path = rl.train_with_dpo(traces, config)

    assert os.path.exists(os.path.join(path, "adapter_config.json"))


def test_memory_trainer_saves_a_model(tiny_model):
    memories = [
        {"initial_memory": f"memory {i}", "final_memory": f"edited {i}"}
        for i in range(10)
    ]
    trainer = memory_trainer.MemoryTrainer(model_name=tiny_model)

    assert trainer.train(memories, memories, output_dir="memory", epochs=1)
    assert os.path.exists(os.path.join("memory", "config.json"))
