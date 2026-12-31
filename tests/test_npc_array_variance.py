import pytest

from npcpy.npc_array import NPCArray

ANSWERS = {
    "same": {"a": "Paris it is", "b": "paris it is", "c": "Paris it is"},
    "different": {"a": "yes", "b": "no", "c": "maybe"},
    "partly": {"a": "red blue", "b": "red green", "c": "red blue"},
}


@pytest.fixture
def infer(monkeypatch):
    def fake_response(prompt, model=None, **kwargs):
        return {"response": ANSWERS[prompt][model]}

    monkeypatch.setattr("npcpy.llm_funcs.get_llm_response", fake_response)

    def run(models, prompts):
        return NPCArray.from_llms(models, providers="ollama").infer(prompts)

    return run


def test_variance_compares_the_models_for_each_prompt(infer):
    result = infer(["a", "b", "c"], ["same", "different", "partly"]).variance().collect()
    assert result.shape == (3,)
    assert result.tolist() == pytest.approx([0.0, 1.0, 4 / 9])


def test_variance_of_one_prompt(infer):
    result = infer(["a", "b"], "different").variance().collect()
    assert result.tolist() == [1.0]


def test_variance_of_a_single_model_is_zero(infer):
    result = infer(["a"], ["same", "different"]).variance().collect()
    assert result.tolist() == [0.0, 0.0]


def test_variance_accepts_mapped_values(infer):
    result = infer(["a", "b"], ["same", "different"]).map(len).variance().collect()
    assert result.tolist() == [0.0, 1.0]
