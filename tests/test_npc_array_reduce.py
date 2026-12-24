import numpy as np
import pytest

from npcpy.npc_array import NPCArray

ANSWERS = {"Is water wet?": "yes", "Is fire cold?": "definitely not"}


@pytest.fixture
def answers(monkeypatch):
    def fake_response(prompt, **kwargs):
        if prompt.startswith("Given these different perspectives"):
            return {"response": "Yes." if "yes" in prompt else "No, fire is hot."}
        return {"response": ANSWERS[prompt]}

    monkeypatch.setattr("npcpy.llm_funcs.get_llm_response", fake_response)
    return NPCArray.from_llms(["a", "b"], providers="ollama").infer(list(ANSWERS))


def test_vote_keeps_the_whole_answer(answers):
    assert answers.vote().collect().tolist() == ["yes", "definitely not"]


def test_concat_keeps_the_whole_answer(answers):
    assert answers.reduce("concat").collect().tolist() == [
        "yes\n---\nyes",
        "definitely not\n---\ndefinitely not",
    ]


def test_consensus_keeps_the_whole_answer(answers):
    assert answers.consensus().collect().tolist() == ["Yes.", "No, fire is hot."]


def test_custom_function_keeps_the_whole_answer(answers):
    result = answers.reduce(lambda responses: " & ".join(responses)).collect()
    assert result.tolist() == ["yes & yes", "definitely not & definitely not"]


def test_vote_keeps_a_float_after_an_int(answers):
    scores = {"yes": 1, "definitely not": 0.5}
    assert answers.map(scores.get).vote().collect().tolist() == [1, 0.5]


def test_numbers_still_give_a_numeric_array(answers):
    result = answers.map(len).vote().collect()
    assert result.tolist() == [3, 14]
    assert np.issubdtype(result.data.dtype, np.integer)
