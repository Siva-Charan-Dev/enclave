"""Both engines have to pass the same tests, so either can serve a site."""

import asyncio

import pytest
from fakes import FakeModel, call

from enclave.agents import ENGINES, REFUSAL, Delta, Finish, Run, ToolUse
from enclave.llm import ModelError, ModelServer, _merge
from enclave.search import Passage

DOCS = {
    "leave": [Passage("a", "d1", "Leave", "You get 28 days.", 1.0)],
    "sick": [Passage("b", "d2", "Sick", "Call by nine.", 1.0), Passage("a", "d1", "Leave", "You get 28 days.", 0.5)],
}


def play(engine, model, question="leave", check=False, **kw):
    searched = []

    def find(q):
        searched.append(q)
        return DOCS.get(q, [])

    async def go():
        run = Run(model.server(), "small", [{"role": "user", "content": question}], find, check=check, **kw)
        return [e async for e in ENGINES[engine]().run(run)]

    events = asyncio.run(go())
    return events, events[-1], searched


@pytest.fixture(params=list(ENGINES))
def engine(request):
    return request.param


def test_search_first_then_a_cited_answer(engine):
    model = FakeModel("You get 28 days [1].")
    events, end, searched = play(engine, model)
    assert searched == ["leave"] and events[0] == ToolUse("search_documents", "leave", 1)
    assert "".join(e.text for e in events if isinstance(e, Delta)) == end.text == "You get 28 days [1]."
    assert end.cited == [1] and end.invented == [] and end.reason == "stop" and not end.refused and end.sources[0].document_id == "d1"
    assert model.requests[0]["messages"][0]["role"] == "system" and "[1] Leave" in model.requests[0]["messages"][-1]["content"]


def test_the_model_searches_again_and_numbers_stay_stable(engine):
    model = FakeModel([call(query="sick")], "Call by nine [2], 28 days [1], and more [7].")
    events, end, searched = play(engine, model)
    assert searched == ["leave", "sick"] and [s.id for s in end.sources] == ["a", "b"]
    assert end.cited == [1, 2] and end.invented == [7] and end.steps == 2
    assert end.usage.prompt == 20 and end.usage.completion == 10


def test_several_searches_at_once(engine):
    _, end, searched = play(engine, FakeModel([call(id="1", query="leave"), call(id="2", query="sick")], "ok"), search_first=False)
    assert sorted(searched) == ["leave", "sick"] and [s.id for s in end.sources] == ["a", "b"]


def test_a_model_that_never_stops_searching_has_to_answer(engine):
    model = FakeModel([call(query="sick")])
    _, end, _ = play(engine, model, max_steps=3)
    assert len(model.requests) == 3 and "tools" not in model.requests[-1] and end.steps == 3 and end.reason == "stop"


def test_bad_tool_calls_are_told_to_the_model(engine):
    bad = [
        call("delete_everything", id="1"),
        {"id": "2", "type": "function", "function": {"name": "search_documents", "arguments": "{oops"}},
        call(id="3", query=" "),
    ]
    model = FakeModel(bad, "sorry")
    _, end, searched = play(engine, model, search_first=False)
    assert searched == [] and end.text == "sorry"
    assert [m["content"].startswith("Error") for m in model.requests[1]["messages"][-3:]] == [True] * 3


def test_the_callers_tools_go_back_to_the_caller(engine):
    tool = {"type": "function", "function": {"name": "send_mail", "parameters": {"type": "object"}}}
    model = FakeModel([call(id="1", query="sick"), call("send_mail", id="2", to="x")])
    _, end, searched = play(engine, model, search_first=False, client_tools=[tool])
    assert end.reason == "tool_calls" and [c["function"]["name"] for c in end.tool_calls] == ["send_mail"] and searched == []


def test_passages_are_wrapped_in_a_mark_nobody_can_guess(engine):
    marks = set()
    for _ in range(2):
        model = FakeModel("You get 28 days [1].")
        play(engine, model)
        tool = next(m["content"] for m in model.requests[0]["messages"] if m["role"] == "tool")
        marks.add(tool.split(">")[0])
        assert tool.split(">")[0].replace("<", "</") + ">" in tool and "28 days" in tool
        quote = tool.split("\n</passages")[0].split("\n")[1:]
        assert quote and all(line.startswith("> ") for line in quote)  # also lines that pretend to be the end of the quote
    assert len(marks) == 2


def test_check_refuses_before_answering(engine):
    model = FakeModel("NO", "You get 28 days [1].")
    events, end, _ = play(engine, model, check=True)
    assert end.refused and end.text == REFUSAL and len(model.requests) == 1 and end.usage.prompt == 10
    assert "".join(e.text for e in events if isinstance(e, Delta)) == REFUSAL
    assert "tools" not in model.requests[0] and "You get 28 days." in model.requests[0]["messages"][1]["content"]


@pytest.mark.parametrize("verdict", ["YES", "Hm, not sure"])
def test_check_lets_the_answer_through(engine, verdict):
    model = FakeModel(verdict, "You get 28 days [1].")
    events, end, _ = play(engine, model, check=True)
    assert end.text == "You get 28 days [1]." and end.cited == [1] and end.usage.prompt == 20
    assert verdict not in "".join(e.text for e in events if isinstance(e, Delta))  # the verdict itself is not shown


def test_refusal(engine):
    assert play(engine, FakeModel(REFUSAL))[1].refused
    assert play(engine, FakeModel("I can’t find this in the documents."))[1].refused


@pytest.mark.parametrize(
    ("model", "code"),
    [(FakeModel(500), "model_failed"), (FakeModel(400), "model_rejected"), (FakeModel("half an answer", cut=True), "model_failed")],
)
def test_a_broken_model_server_is_an_error_not_an_answer(engine, model, code):
    with pytest.raises(ModelError) as e:
        play(engine, model)
    assert e.value.code == code


def test_unreachable_model_server(engine):
    async def go():
        return [
            e
            async for e in ENGINES[engine]().run(
                Run(ModelServer("http://127.0.0.1:9/v1"), "m", [{"role": "user", "content": "x"}], lambda q: [])
            )
        ]

    with pytest.raises(ModelError) as e:
        asyncio.run(go())
    assert e.value.code == "model_unreachable"


def test_tool_calls_that_all_have_index_zero():
    calls = {}
    for id in "ab":
        _merge(calls, {"index": 0, "id": id, "function": {"name": id, "arguments": "{}"}})
    assert [c["function"]["name"] for c in calls.values()] == ["a", "b"]


def test_the_last_event_is_always_finish(engine):
    assert isinstance(play(engine, FakeModel("x"))[1], Finish)
