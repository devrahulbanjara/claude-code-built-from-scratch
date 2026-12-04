import asyncio
import sys

import click

from agent.agent import Agent
from agent.events import AgentEventType
from tools.base import ToolConfirmation
from ui.tui import TUI, get_console

console = get_console()


class CLI:
    def __init__(self):
        self.agent: Agent | None = None
        self.tui = TUI(console)

    async def confirm(self, confirmation: ToolConfirmation) -> bool:
        console.print(f"\n[warning]{confirmation.description}[/warning]")
        console.print(confirmation.params, markup=False)
        try:
            return await asyncio.to_thread(
                click.confirm, "Allow this action?", default=False
            )
        except click.Abort:
            # Ctrl-C or no terminal to ask on: treat it as a refusal.
            return False

    async def run_single(self, message: str) -> str | None:
        async with Agent(confirm=self.confirm) as agent:
            self.agent = agent
            return await self._process_message(message)

    async def _process_message(self, message: str) -> str | None:
        if not self.agent:
            return None

        assistant_streaming = False
        final_response: str | None = None

        async for event in self.agent.run(message):
            if event.type == AgentEventType.TEXT_DELTA:
                content = event.data.get("content", "")
                if not assistant_streaming:
                    self.tui.begin_assistant()
                    assistant_streaming = True
                self.tui.stream_assistant_delta(content)
            elif event.type == AgentEventType.TEXT_COMPLETE:
                final_response = event.data.get("content")
                if assistant_streaming:
                    self.tui.end_assistant()
                    assistant_streaming = False
            elif event.type == AgentEventType.TOOL_CALL_START:
                if assistant_streaming:
                    self.tui.end_assistant()
                    assistant_streaming = False
                self.tui.tool_call_start(
                    event.data.get("name", ""), event.data.get("arguments", {})
                )
            elif event.type == AgentEventType.TOOL_CALL_COMPLETE:
                self.tui.tool_call_complete(
                    event.data.get("name", ""),
                    event.data.get("success", False),
                    event.data.get("error"),
                )
            elif event.type == AgentEventType.AGENT_ERROR:
                error = event.data.get("error", "Unknown Error")
                console.print(f"\n[error]Error: {error}[/error]")

        return final_response


@click.command()
@click.argument("prompt", required=False)
@click.pass_context
def main(ctx: click.Context, prompt: str | None):
    """Run the coding agent on PROMPT in the current directory."""
    if not prompt:
        click.echo(ctx.get_help())
        ctx.exit(2)

    cli = CLI()
    result = asyncio.run(cli.run_single(prompt))
    if result is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
