from types import SimpleNamespace as NS

import httpx
import pytest
from openai import APIConnectionError

from client import llm_client
from client.llm_client import LLMClient
from client.response import StreamEventType


def chunk(content=None, tool_calls=None, finish_reason=None, usage=None):
    delta = NS(content=content, tool_calls=tool_calls)
    return NS(
        choices=[NS(delta=delta, finish_reason=finish_reason)],
        usage=usage,
    )


def tool_delta(index, id=None, name=None, arguments=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=arguments))


class FakeStream:
    def __init__(self, chunks, fail_after=None):
        self.chunks = chunks
        self.fail_after = fail_after

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for i, item in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise connection_error()
            yield item


def connection_error():
    return APIConnectionError(request=httpx.Request("POST", "http://test"))


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_client(*responses):
    client = LLMClient()
    completions = FakeCompletions(responses)
    client._client = NS(chat=NS(completions=completions))
    return client, completions


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def sleep(_):
        return None

    monkeypatch.setattr(llm_client.asyncio, "sleep", sleep)


async def collect(client, **kwargs):
    return [
        e
        async for e in client.chat_completions(
            [{"role": "user", "content": "x"}], **kwargs
        )
    ]


async def test_streamed_tool_call_pieces_are_assembled():
    usage = NS(
        prompt_tokens=7,
        completion_tokens=3,
        total_tokens=10,
        prompt_tokens_details=None,
    )
    stream = FakeStream(
        [
            chunk(content="Let me look."),
            chunk(tool_calls=[tool_delta(0, id="call_a", name="read_file")]),
            chunk(tool_calls=[tool_delta(0, arguments='{"path": ')]),
            chunk(tool_calls=[tool_delta(1, id="call_b", name="read_file")]),
            chunk(tool_calls=[tool_delta(0, arguments='"a.txt"}')]),
            chunk(tool_calls=[tool_delta(1, arguments='{"path": "b.txt"}')]),
            chunk(finish_reason="tool_calls"),
            NS(choices=[], usage=usage),
        ]
    )
    client, completions = make_client(stream)

    events = await collect(client, tools=[{"name": "read_file"}])

    assert [e.type for e in events] == [
        StreamEventType.TEXT_DELTA,
        StreamEventType.MESSAGE_COMPLETE,
    ]
    done = events[-1]
    assert done.finish_reason == "tool_calls"
    assert [(c.call_id, c.arguments) for c in done.tool_calls] == [
        ("call_a", '{"path": "a.txt"}'),
        ("call_b", '{"path": "b.txt"}'),
    ]
    assert done.usage.total_tokens == 10
    assert done.usage.cached_tokens == 0
    assert completions.calls[0]["tool_choice"] == "auto"
    assert completions.calls[0]["tools"][0]["function"]["name"] == "read_file"


async def test_connection_error_before_output_is_retried():
    client, completions = make_client(
        connection_error(),
        FakeStream([chunk(content="hi"), chunk(finish_reason="stop")]),
    )

    events = await collect(client)

    assert len(completions.calls) == 2
    assert [e.type for e in events] == [
        StreamEventType.TEXT_DELTA,
        StreamEventType.MESSAGE_COMPLETE,
    ]


async def test_connection_error_mid_stream_is_not_retried():
    stream = FakeStream([chunk(content="partial"), chunk(content="more")], fail_after=1)
    client, completions = make_client(stream, FakeStream([chunk(content="dup")]))

    events = await collect(client)

    # Retrying here would replay "partial" to the user, so report the error.
    assert len(completions.calls) == 1
    assert [e.type for e in events] == [
        StreamEventType.TEXT_DELTA,
        StreamEventType.ERROR,
    ]


async def test_gives_up_after_max_retries():
    client, completions = make_client(*[connection_error() for _ in range(4)])

    events = await collect(client)

    assert len(completions.calls) == 4
    assert events[-1].type == StreamEventType.ERROR
    assert "Connection error" in events[-1].error


async def test_non_streaming_response_with_tool_calls():
    message = NS(
        content=None,
        tool_calls=[
            NS(id="call_1", function=NS(name="read_file", arguments='{"path": "x"}'))
        ],
    )
    response = NS(choices=[NS(message=message, finish_reason="tool_calls")], usage=None)
    client, _ = make_client(response)

    events = await collect(client, stream=False)

    assert events[0].type == StreamEventType.MESSAGE_COMPLETE
    assert events[0].text_delta is None
    assert events[0].tool_calls[0].name == "read_file"


async def test_non_streaming_empty_choices_is_an_error():
    client, _ = make_client(NS(choices=[], usage=None))

    events = await collect(client, stream=False)

    assert events[0].type == StreamEventType.ERROR


async def test_missing_api_key_is_reported_not_raised(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    events = await collect(LLMClient())

    assert events[0].type == StreamEventType.ERROR
    assert "OPENROUTER_API_KEY" in events[0].error


def test_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("MODEL", "some/other-model")
    assert llm_client.get_model_name() == "some/other-model"

    monkeypatch.delenv("MODEL")
    assert llm_client.get_model_name() == llm_client.DEFAULT_MODEL
