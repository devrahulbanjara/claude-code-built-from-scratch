import asyncio
import os
from collections.abc import AsyncGenerator
from typing import Any

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AsyncOpenAI, RateLimitError

from client.response import (
    StreamEvent,
    StreamEventType,
    TextDelta,
    TokenUsage,
    ToolCall,
)

load_dotenv()

DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


def get_model_name() -> str:
    return os.getenv("MODEL") or DEFAULT_MODEL


def _parse_usage(usage: Any) -> TokenUsage | None:
    if not usage:
        return None
    details = getattr(usage, "prompt_tokens_details", None)
    return TokenUsage(
        prompt_tokens=usage.prompt_tokens or 0,
        completion_tokens=usage.completion_tokens or 0,
        total_tokens=usage.total_tokens or 0,
        cached_tokens=getattr(details, "cached_tokens", None) or 0,
    )


class LLMClient:
    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._max_retries: int = 3

    def get_client(self) -> AsyncOpenAI | None:
        if self._client is None:
            api_key = os.getenv("OPENROUTER_API_KEY")
            base_url = os.getenv("BASE_URL")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY is not set in the environment")
            if not base_url:
                raise ValueError("BASE_URL is not set in the environment")
            self._client = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.close()
            self._client = None

    def _build_tools(self, tools: list[dict[str, Any]]):
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                },
            }
            for tool in tools
        ]

    async def chat_completions(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = True,
    ) -> AsyncGenerator[StreamEvent]:
        try:
            client = self.get_client()
        except ValueError as e:
            yield StreamEvent(type=StreamEventType.ERROR, error=str(e))
            return

        kwargs = {
            "model": get_model_name(),
            "messages": messages,
            "stream": stream,
        }

        if tools:
            kwargs["tools"] = self._build_tools(tools)
            kwargs["tool_choice"] = "auto"

        for attempt in range(self._max_retries + 1):
            # Once any part of a streamed reply has been yielded, retrying would
            # make the caller see duplicated text, so only retry before that.
            emitted = False
            try:
                if stream:
                    async for response in self._stream_response(client, kwargs):
                        emitted = True
                        yield response
                else:
                    event = await self._non_stream_response(client, kwargs)
                    yield event
                return
            except RateLimitError as e:
                if attempt < self._max_retries and not emitted:
                    wait_time = 2**attempt
                    await asyncio.sleep(wait_time)
                else:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"Rate limit exceeded: {e}",
                    )
                    return
            except APIConnectionError as e:
                if attempt < self._max_retries and not emitted:
                    wait_time = 2**attempt
                    await asyncio.sleep(wait_time)
                else:
                    yield StreamEvent(
                        type=StreamEventType.ERROR,
                        error=f"Connection error: {e}",
                    )
                    return
            except APIError as e:
                yield StreamEvent(
                    type=StreamEventType.ERROR,
                    error=f"API error: {e}",
                )
                return

    async def _stream_response(self, client: AsyncOpenAI, kwargs: dict[str, Any]):
        response = await client.chat.completions.create(**kwargs)

        finish_reason: str | None = None
        usage: TokenUsage | None = None
        tool_calls: dict[int, dict[str, Any]] = {}

        async for chunk in response:
            if getattr(chunk, "usage", None):
                usage = _parse_usage(chunk.usage)
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            if delta.content:
                yield StreamEvent(
                    type=StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta(content=delta.content),
                )

            if delta.tool_calls:
                for tool_call_delta in delta.tool_calls:
                    idx = tool_call_delta.index

                    # The first piece carries the id and name; later pieces
                    # only append more of the JSON arguments.
                    call = tool_calls.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    if tool_call_delta.id:
                        call["id"] = tool_call_delta.id
                    function = tool_call_delta.function
                    if function and function.name:
                        call["name"] += function.name
                    if function and function.arguments:
                        call["arguments"] += function.arguments

        yield StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason,
            usage=usage,
            tool_calls=[
                ToolCall(
                    call_id=call["id"] or f"call_{idx}",
                    name=call["name"],
                    arguments=call["arguments"],
                )
                for idx, call in sorted(tool_calls.items())
            ],
        )

    async def _non_stream_response(
        self, client: AsyncOpenAI, kwargs: dict[str, Any]
    ) -> StreamEvent:
        response = await client.chat.completions.create(**kwargs)
        if not response.choices:
            # Overloaded free models sometimes answer with no choices at all.
            return StreamEvent(
                type=StreamEventType.ERROR,
                error="The model returned an empty response (no choices)",
            )
        choice = response.choices[0]
        message = choice.message

        text_delta = None

        if message.content:
            text_delta = TextDelta(content=message.content)

        return StreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            text_delta=text_delta,
            finish_reason=choice.finish_reason,
            usage=_parse_usage(response.usage),
            tool_calls=[
                ToolCall(
                    call_id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=tool_call.function.arguments or "",
                )
                for tool_call in message.tool_calls or []
            ],
        )
