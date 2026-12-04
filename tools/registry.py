import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from tools.base import Tool, ToolConfirmation, ToolInvocation, ToolResult
from tools.builtin import get_all_builtin_tools

logger = logging.getLogger(__name__)

# Asked before a mutating tool (write, shell, ...) runs. Returns True to allow.
ConfirmCallback = Callable[[ToolConfirmation], Awaitable[bool]]


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            logger.warning(f"Overwriting existing tool: {tool}")

        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def unregister(self, name: str) -> bool:
        if name in self._tools:
            del self._tools[name]
            return True

        return False

    def get(self, name: str) -> Tool | None:
        if name in self._tools:
            return self._tools[name]
        return None

    def get_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self.get_tools()]

    async def invoke(
        self,
        name: str,
        params: dict[str, Any],
        cwd: Path | None,
        confirm: ConfirmCallback | None = None,
    ) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult.error_result(
                f"Unknown tool: {name}", metadata={"tool_name": name}
            )

        validation_errors = tool.validate_params(params)
        if validation_errors:
            return ToolResult.error_result(
                f"Invalid parameters: {'; '.join(validation_errors)}",
                metadata={"tool_name": name, "validation_errors": validation_errors},
            )

        invocation = ToolInvocation(
            params=params,
            cwd=cwd or Path.cwd(),
        )
        try:
            confirmation = await tool.get_confirmation(invocation)
            # Mutating tools are denied unless a confirm callback approves them,
            # so a headless run can never write files or run commands silently.
            if confirmation is not None and (
                confirm is None or not await confirm(confirmation)
            ):
                return ToolResult.error_result(
                    f"The user did not approve running {name}.",
                    metadata={"tool_name": name, "denied": True},
                )
            return await tool.execute(invocation)
        except Exception as e:
            logger.exception(f"Tool {name} raised unexpected error.")
            return ToolResult.error_result(
                f"Internal error: {e!s}", metadata={"tool_name": name}
            )


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    for tool_class in get_all_builtin_tools():
        registry.register(tool_class())
    return registry
