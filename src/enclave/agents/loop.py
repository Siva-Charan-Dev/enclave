"""Engine 1: a plain loop. Nothing hidden, few dependencies, easy to step through."""

from collections.abc import AsyncIterator

from ..llm import Turn
from .base import Event, Run


class LoopEngine:
    async def run(self, run: Run) -> AsyncIterator[Event]:
        messages, uses = await run.start()
        for use in uses:
            yield use
        while True:
            turn = None
            async for part in run.think(messages):
                if isinstance(part, Turn):
                    turn = part
                else:
                    yield part
            if not turn.tool_calls or run.for_client(turn):
                yield run.finish(turn)
                return
            results, uses = await run.use(turn.tool_calls)
            messages += [turn.message(), *results]
            for use in uses:
                yield use
