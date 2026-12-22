import polars as pl
import pytest

from npcpy.npc_array import NPCArray, npc_udf, register_polars_namespace


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    monkeypatch.setattr(
        "npcpy.llm_funcs.get_llm_response",
        lambda prompt, model, **kwargs: {"response": f"{model}: {prompt}"},
    )


def test_namespace_answers_every_row():
    register_polars_namespace()
    df = pl.DataFrame({"text": ["Hello", "How are you?"]})

    result = df.npc.infer(NPCArray.from_llms("a"), "text", output_col="answer")

    assert result.to_dict(as_series=False) == {
        "text": ["Hello", "How are you?"],
        "answer": ["a: Hello", "a: How are you?"],
    }


def test_several_models_give_a_list_per_row():
    df = pl.DataFrame({"text": ["Hello", "How are you?", "Bye"]})
    udf = npc_udf("infer", NPCArray.from_llms(["a", "b"]), pl.col("text"))

    assert df.select(udf)["text"].to_list() == [
        ["a: Hello", "b: Hello"],
        ["a: How are you?", "b: How are you?"],
        ["a: Bye", "b: Bye"],
    ]


@pytest.mark.parametrize("models, answer", [("a", "a: Hello"), (["a", "b"], ["a: Hello", "b: Hello"])])
def test_null_rows_stay_null(models, answer):
    df = pl.DataFrame({"text": [None, "Hello", None]})
    udf = npc_udf("infer", NPCArray.from_llms(models), pl.col("text"))

    assert df.select(udf)["text"].to_list() == [None, answer, None]
    assert df.head(1).select(udf)["text"].to_list() == [None]
    assert df.head(0).select(udf)["text"].to_list() == []


def test_predict():
    from sklearn.tree import DecisionTreeClassifier

    df = pl.DataFrame({"a": [1, 3, 5, 7], "b": [2, 4, 6, 8]})
    models = NPCArray.from_sklearn(DecisionTreeClassifier().fit(df.to_numpy(), [0, 0, 1, 1]))
    udf = npc_udf("predict", models, pl.concat_list("a", "b"))

    assert df.select(udf.cast(pl.Int64).alias("c"))["c"].to_list() == [0, 0, 1, 1]
