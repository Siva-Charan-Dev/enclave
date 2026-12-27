"""Engine 2: the same agent as a LangGraph state graph. Worth it once a flow needs branches, pauses or saved state."""

import operator
from collections.abc import AsyncIterator
from typing import Annotated, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ..llm import Turn
from .base import Event, Run


class State(TypedDict):
    messages: Annotated[list[dict], operator.add]
    turn: Turn | None


async def _start(state: State, runtime: Runtime[Run]) -> dict:
    messages, uses = await runtime.context.start()
    write = get_stream_writer()
    for use in uses:
        write(use)
    return {"messages": messages}


async def _model(state: State, runtime: Runtime[Run]) -> dict:
    write, turn = get_stream_writer(), None
    async for part in runtime.context.think(state["messages"]):
        if isinstance(part, Turn):
            turn = part
        else:
            write(part)
    return {"turn": turn}


async def _tools(state: State, runtime: Runtime[Run]) -> dict:
    results, uses = await runtime.context.use(state["turn"].tool_calls)
    write = get_stream_writer()
    for use in uses:
        write(use)
    return {"messages": [state["turn"].message(), *results]}


async def _finish(state: State, runtime: Runtime[Run]) -> dict:
    get_stream_writer()(runtime.context.finish(state["turn"]))
    return {}


def _next(state: State, runtime: Runtime[Run]) -> str:
    turn = state["turn"]
    return "finish" if not turn.tool_calls or runtime.context.for_client(turn) else "tools"


def _build():
    g = StateGraph(State, context_schema=Run)
    for name, node in (("start", _start), ("model", _model), ("tools", _tools), ("finish", _finish)):
        g.add_node(name, node)
    g.add_edge(START, "start")
    g.add_edge("start", "model")
    g.add_conditional_edges("model", _next, ["tools", "finish"])
    g.add_edge("tools", "model")
    g.add_edge("finish", END)
    return g.compile()


class GraphEngine:
    def __init__(self):
        self._graph = _build()

    async def run(self, run: Run) -> AsyncIterator[Event]:
        limit = {"recursion_limit": 2 * run.max_steps + 5}
        async for event in self._graph.astream({"messages": [], "turn": None}, limit, context=run, stream_mode="custom"):
            yield event
