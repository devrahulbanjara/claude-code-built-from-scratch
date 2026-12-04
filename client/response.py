from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class TextDelta:
    content: str

    def __str__(self) -> str:
        return self.content


class StreamEventType(str, Enum):
    TEXT_DELTA = "text_delta"
    MESSAGE_COMPLETE = "message_complete"
    ERROR = "error"


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int | None = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cached_tokens=(self.cached_tokens or 0) + (other.cached_tokens or 0),
        )


@dataclass
class ToolCall:
    """A complete tool call requested by the model.

    `arguments` is the raw JSON string exactly as the model produced it; the
    agent parses it so that malformed JSON can be reported back to the model.
    """

    call_id: str
    name: str
    arguments: str = ""

    def to_openai(self) -> dict:
        return {
            "id": self.call_id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass
class StreamEvent:
    type: StreamEventType
    text_delta: TextDelta | None = None
    error: str | None = None
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
