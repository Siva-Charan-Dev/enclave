"""Traces with OpenTelemetry: how long search and each call of the model took, for one request.

Spans hold names, counts and codes, never text of questions, documents or answers. They go to a collector inside the client's network.
The names follow OpenTelemetry's conventions for generative AI, so existing dashboards understand them.
"""

from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import extract
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from ..llm import ModelError, ModelServer, Turn

OFF = trace.NoOpTracer()


def make_tracer(url: str) -> trace.Tracer:
    """`url` is the address for traces of an OTLP collector, for example http://collector:4318/v1/traces."""
    provider = TracerProvider(resource=Resource.create({"service.name": "enclave-site"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url)))
    return provider.get_tracer("enclave")


class Trace:
    """One request. The parent is handed on by hand, as parts of the request run in other threads and tasks."""

    def __init__(self, tracer: trace.Tracer, name: str, headers, **attributes):
        self.tracer = tracer
        self.root = tracer.start_span(name, context=extract(dict(headers)), kind=trace.SpanKind.SERVER, attributes=attributes)
        self._inside = trace.set_span_in_context(self.root)

    @contextmanager
    def step(self, name: str, **attributes):
        span = self.tracer.start_span(name, context=self._inside, kind=trace.SpanKind.CLIENT, attributes=attributes)
        try:
            yield span
        except BaseException as e:
            fail(span, e.code if isinstance(e, ModelError) else type(e).__name__)
            raise
        finally:
            span.end()

    def end(self, failure: str | None, **attributes) -> None:
        self.root.set_attributes(attributes)
        if failure:
            fail(self.root, failure)
        self.root.end()


def fail(span: trace.Span, code: str) -> None:
    span.set_attribute("error.type", code)  # only the code: the message of an error could quote a document
    span.set_status(trace.StatusCode.ERROR)


class TracedServer:
    """A model server that notes each call in the trace of one request."""

    def __init__(self, server: ModelServer, of: Trace):
        self._server, self._trace = server, of

    async def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None, **options):
        about = {"gen_ai.operation.name": "chat", "gen_ai.request.model": model}
        with self._trace.step(f"chat {model}", **about) as span:
            async for part in self._server.chat(model, messages, tools, **options):
                if isinstance(part, Turn):
                    used = {"gen_ai.usage.input_tokens": part.usage.prompt, "gen_ai.usage.output_tokens": part.usage.completion}
                    span.set_attributes(used | {"gen_ai.response.finish_reasons": [part.finish]})
                yield part
