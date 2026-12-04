from dataclasses import dataclass, field
from typing import Any

from client.llm_client import get_model_name
from client.response import ToolCall
from prompts.system import get_system_prompt
from utils.text import count_tokens


@dataclass
class MessageItem:
    role: str
    content: str
    token_count: int | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"role": self.role}

        if self.role == "assistant":
            # An assistant turn that only calls tools has no text; the API
            # expects `content: null` there rather than a missing key.
            result["content"] = self.content or None
            if self.tool_calls:
                result["tool_calls"] = [call.to_openai() for call in self.tool_calls]
        else:
            result["content"] = self.content

        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id

        return result


class ContextManager:
    def __init__(self) -> None:
        self._system_prompt = get_system_prompt()
        self.messages: list[MessageItem] = []
        self.model_name: str = get_model_name()

    def add_user_message(self, content: str) -> None:
        item = MessageItem(
            role="user",
            content=content,
            token_count=count_tokens(text=content, model=self.model_name),
        )

        self.messages.append(item)

    def add_assistant_message(
        self, content: str | None, tool_calls: list[ToolCall] | None = None
    ) -> None:
        content = content or ""
        item = MessageItem(
            role="assistant",
            content=content,
            token_count=count_tokens(text=content, model=self.model_name),
            tool_calls=list(tool_calls or []),
        )

        self.messages.append(item)

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        item = MessageItem(
            role="tool",
            content=content,
            token_count=count_tokens(text=content, model=self.model_name),
            tool_call_id=tool_call_id,
        )

        self.messages.append(item)

    def get_messages(self) -> list[dict[str, Any]]:
        messages = []

        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})

        for item in self.messages:
            messages.append(item.to_dict())

        return messages
