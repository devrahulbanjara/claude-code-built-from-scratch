"""Test doubles so the agent can run without network access or an API key."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from client.response import (
    StreamEvent,
    StreamEventType,
    TextDelta,
    TokenUsage,
    ToolCall,
)


def text_turn(text: str, usage: TokenUsage | None = None) -> list[StreamEvent]:
    """A model turn that streams `text` and then finishes."""
    return [
        StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=TextDelta(text)),
        StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE, finish_reason="stop", usage=usage
        ),
    ]


def tool_turn(*calls: ToolCall, text: str = "") -> list[StreamEvent]:
    """A model turn that asks for one or more tool calls."""
    events = []
    if text:
        events.append(
            StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=TextDelta(text))
        )
    events.append(
        StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason="tool_calls",
            tool_calls=list(calls),
        )
    )
    return events


def error_turn(message: str) -> list[StreamEvent]:
    return [StreamEvent(type=StreamEventType.ERROR, error=message)]


class FakeLLMClient:
    """Replays scripted turns and records the messages sent for each one."""

    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        self.turns = list(turns)
        self.requests: list[list[dict[str, Any]]] = []
        self.closed = False

    async def chat_completions(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = True,
    ) -> AsyncGenerator[StreamEvent]:
        # copy so later mutations of the history don't change what we recorded
        self.requests.append([dict(message) for message in messages])
        if not self.turns:
            raise AssertionError("the agent asked for more turns than scripted")
        for event in self.turns.pop(0):
            yield event

    async def close(self) -> None:
        self.closed = True
