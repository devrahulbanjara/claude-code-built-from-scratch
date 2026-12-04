from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, Self

from agent.events import AgentEvent, AgentEventType
from client.llm_client import LLMClient
from client.response import StreamEventType, TokenUsage, ToolCall
from context.manager import ContextManager
from tools.base import ToolResult
from tools.registry import ConfirmCallback, create_default_registry

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS = 25


class Agent:
    def __init__(
        self,
        cwd: Path | None = None,
        confirm: ConfirmCallback | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
    ):
        self.client = LLMClient()
        self.context_manager = ContextManager()
        self.tool_registry = create_default_registry()
        self.cwd = Path(cwd or Path.cwd()).resolve()
        self.confirm = confirm
        self.max_turns = max_turns
        self.usage: TokenUsage | None = None

    async def run(self, message: str):
        yield AgentEvent.agent_start(message)

        self.context_manager.add_user_message(content=message)

        final_response: str | None = None
        self.usage = None

        try:
            async for event in self._agentic_loop():
                yield event

                if event.type == AgentEventType.TEXT_COMPLETE:
                    final_response = event.data.get("content")
        except Exception as e:
            logger.exception("Agent loop failed")
            yield AgentEvent.agent_error(f"Unexpected error: {e}")

        yield AgentEvent.agent_end(final_response, self.usage)

    async def _agentic_loop(self) -> AsyncGenerator[AgentEvent]:
        tool_schemas = self.tool_registry.get_schemas()

        # One turn = one model call. Keep going while the model asks for tools,
        # but cap the number of turns so a confused model can't loop forever.
        for _ in range(self.max_turns):
            response_text = ""
            tool_calls: list[ToolCall] = []
            error: str | None = None

            async for event in self.client.chat_completions(
                messages=self.context_manager.get_messages(),
                tools=tool_schemas if tool_schemas else None,
            ):
                if event.type == StreamEventType.TEXT_DELTA:
                    if event.text_delta:
                        content = event.text_delta.content
                        response_text += content
                        yield AgentEvent.text_delta(content=content)
                elif event.type == StreamEventType.MESSAGE_COMPLETE:
                    tool_calls = event.tool_calls
                    if event.text_delta and not response_text:
                        # non-streaming responses carry the whole text here
                        response_text = event.text_delta.content
                        yield AgentEvent.text_delta(content=response_text)
                    if event.usage:
                        self.usage = (
                            event.usage
                            if self.usage is None
                            else self.usage + event.usage
                        )
                elif event.type == StreamEventType.ERROR:
                    error = event.error or "Unknown error occurred"

            if error:
                # Don't record a half-finished assistant turn; the history stays
                # valid so the next user message can retry cleanly.
                yield AgentEvent.agent_error(error)
                break

            self.context_manager.add_assistant_message(
                content=response_text or None, tool_calls=tool_calls
            )

            if response_text:
                yield AgentEvent.text_complete(response_text)

            if not tool_calls:
                break

            for call in tool_calls:
                async for event in self._run_tool_call(call):
                    yield event
        else:
            yield AgentEvent.agent_error(
                f"Stopped after {self.max_turns} turns without a final answer."
            )

    async def _run_tool_call(self, call: ToolCall) -> AsyncGenerator[AgentEvent]:
        arguments, parse_error = _parse_arguments(call.arguments)
        yield AgentEvent.tool_call_start(call.call_id, call.name, arguments)

        if parse_error:
            result = ToolResult.error_result(parse_error)
        else:
            result = await self.tool_registry.invoke(
                call.name, arguments, self.cwd, confirm=self.confirm
            )

        # Every tool call must get a tool message back, even on failure, or the
        # next request is rejected. Errors are reported to the model so it can
        # correct itself instead of the whole run crashing.
        self.context_manager.add_tool_result(call.call_id, result.to_model_output())
        yield AgentEvent.tool_call_complete(call.call_id, call.name, result)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.client:
            await self.client.close()
            self.client = None


def _parse_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    if not raw or not raw.strip():
        return {}, None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        return {}, f"Tool arguments were not valid JSON ({e}). Received: {raw!r}"
    if not isinstance(parsed, dict):
        return {}, f"Tool arguments must be a JSON object. Received: {raw!r}"
    return parsed, None
