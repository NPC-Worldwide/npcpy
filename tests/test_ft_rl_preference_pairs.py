import pytest

from npcpy.ft import rl


class FakeDataset(list):
    """Stands in for datasets.Dataset, which the base install doesn't include."""

    @classmethod
    def from_list(cls, rows):
        return cls(rows)


@pytest.fixture(autouse=True)
def fake_dataset(monkeypatch):
    monkeypatch.setattr(rl, "Dataset", FakeDataset)


def trace(prompt, output, reward):
    return {"task_prompt": prompt, "final_output": output, "reward": reward}


def test_both_answers_of_a_pair_belong_to_its_prompt():
    traces = []
    for i in range(20):
        traces.append(trace(f"question {i}", f"good answer {i}", 8.0))
        traces.append(trace(f"question {i}", f"bad answer {i}", 3.0))

    pairs = rl.create_preference_pairs(traces)

    assert sorted(pairs, key=lambda p: int(p["prompt"].split()[1])) == [
        {
            "prompt": f"question {i}",
            "chosen": f"good answer {i}",
            "rejected": f"bad answer {i}",
        }
        for i in range(20)
    ]


def test_best_answers_of_a_prompt_are_paired_with_its_worst():
    traces = [trace("easy", f"easy {r}", r) for r in (9.0, 8.0, 7.0, 6.0, 5.0)]
    traces += [trace("hard", f"hard {r}", r) for r in (4.0, 3.0, 2.0, 1.0, 0.0)]

    pairs = rl.create_preference_pairs(traces)

    assert pairs == [
        {"prompt": "easy", "chosen": "easy 9.0", "rejected": "easy 5.0"},
        {"prompt": "hard", "chosen": "hard 4.0", "rejected": "hard 0.0"},
    ]


def test_one_answer_per_prompt_gives_no_pairs(capsys):
    traces = [trace("2+2", "4", 1.0), trace("10*5", "15", 0.0)]

    assert rl.train_with_dpo(traces) is None

    printed = capsys.readouterr().out
    assert "two different answers to the same prompt" in printed
    assert "No valid preference pairs. Cannot train." in printed


def test_equal_rewards_or_equal_answers_are_not_paired():
    traces = [
        trace("same reward", "one", 5.0),
        trace("same reward", "two", 5.0),
        trace("same answer", "one", 8.0),
        trace("same answer", "one", 3.0),
    ]

    assert len(rl.create_preference_pairs(traces)) == 0


def test_prompts_can_be_message_lists():
    messages = [{"role": "user", "content": "2+2"}]
    traces = [trace(messages, "4", 1.0), trace(messages, "5", 0.0)]

    assert rl.create_preference_pairs(traces) == [
        {"prompt": str(messages), "chosen": "4", "rejected": "5"}
    ]
