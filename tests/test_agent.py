import json

import pytest

from agent.agent import Agent
from agent.events import AgentEventType
from client.response import TokenUsage, ToolCall
from tests.fakes import FakeLLMClient, error_turn, text_turn, tool_turn
from tools.base import Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "notes.txt").write_text("remember the milk\n")
    return tmp_path


def make_agent(workspace, turns, **kwargs) -> tuple[Agent, FakeLLMClient]:
    agent = Agent(cwd=workspace, **kwargs)
    fake = FakeLLMClient(turns)
    agent.client = fake
    return agent, fake


async def run(agent, message="hi"):
    return [event async for event in agent.run(message)]


def of_type(events, event_type):
    return [event for event in events if event.type == event_type]


def read_call(path, call_id="call_1"):
    return ToolCall(
        call_id=call_id, name="read_file", arguments=json.dumps({"path": path})
    )


async def test_plain_text_reply(workspace):
    agent, fake = make_agent(workspace, [text_turn("Hello!")])

    events = await run(agent)

    assert [e.type for e in events] == [
        AgentEventType.AGENT_START,
        AgentEventType.TEXT_DELTA,
        AgentEventType.TEXT_COMPLETE,
        AgentEventType.AGENT_END,
    ]
    assert events[-1].data["message"] == "Hello!"
    assert len(fake.requests) == 1
    assert fake.requests[0][0]["role"] == "system"
    assert fake.requests[0][-1] == {"role": "user", "content": "hi"}


async def test_tool_call_result_is_sent_back_to_the_model(workspace):
    agent, fake = make_agent(
        workspace,
        [tool_turn(read_call("notes.txt")), text_turn("You need milk.")],
    )

    events = await run(agent, "what do I need?")

    start, complete = (
        of_type(events, AgentEventType.TOOL_CALL_START)[0],
        of_type(events, AgentEventType.TOOL_CALL_COMPLETE)[0],
    )
    assert start.data["arguments"] == {"path": "notes.txt"}
    assert complete.data["success"] is True
    assert events[-1].data["message"] == "You need milk."

    # Second request must carry the assistant tool call and its matching result.
    second = fake.requests[1]
    assistant, tool = second[-2], second[-1]
    assert assistant["role"] == "assistant"
    assert assistant["content"] is None
    assert assistant["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'},
        }
    ]
    assert tool["role"] == "tool"
    assert tool["tool_call_id"] == "call_1"
    assert "remember the milk" in tool["content"]


async def test_parallel_tool_calls_each_get_a_result(workspace):
    agent, fake = make_agent(
        workspace,
        [
            tool_turn(read_call("notes.txt", "a"), read_call("missing.txt", "b")),
            text_turn("done"),
        ],
    )

    await run(agent)

    tool_messages = [m for m in fake.requests[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["a", "b"]
    assert "remember the milk" in tool_messages[0]["content"]
    assert tool_messages[1]["content"].startswith("Error: File not found")


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ('{"path": "notes.txt"', "not valid JSON"),
        ('["notes.txt"]', "must be a JSON object"),
    ],
)
async def test_bad_tool_arguments_are_reported_to_the_model(
    workspace, arguments, expected
):
    call = ToolCall(call_id="call_1", name="read_file", arguments=arguments)
    agent, fake = make_agent(workspace, [tool_turn(call), text_turn("sorry")])

    events = await run(agent)

    complete = of_type(events, AgentEventType.TOOL_CALL_COMPLETE)[0]
    assert complete.data["success"] is False
    assert expected in fake.requests[1][-1]["content"]
    assert events[-1].data["message"] == "sorry"


async def test_unknown_tool_is_reported_to_the_model(workspace):
    call = ToolCall(call_id="call_1", name="rm_rf", arguments="{}")
    agent, fake = make_agent(workspace, [tool_turn(call), text_turn("ok")])

    await run(agent)

    assert "Unknown tool: rm_rf" in fake.requests[1][-1]["content"]


async def test_path_escape_is_denied_inside_the_loop(workspace):
    agent, fake = make_agent(
        workspace, [tool_turn(read_call("../../etc/passwd")), text_turn("ok")]
    )

    await run(agent)

    assert "outside the workspace" in fake.requests[1][-1]["content"]


async def test_stops_after_max_turns(workspace):
    turns = [tool_turn(read_call("notes.txt", f"c{i}")) for i in range(3)]
    agent, fake = make_agent(workspace, turns, max_turns=3)

    events = await run(agent)

    errors = of_type(events, AgentEventType.AGENT_ERROR)
    assert len(errors) == 1
    assert "Stopped after 3 turns" in errors[0].data["error"]
    assert len(fake.requests) == 3
    assert events[-1].type == AgentEventType.AGENT_END


async def test_model_error_does_not_corrupt_history(workspace):
    agent, fake = make_agent(
        workspace, [error_turn("Rate limit exceeded"), text_turn("back again")]
    )

    first = await run(agent, "first")
    assert of_type(first, AgentEventType.AGENT_ERROR)[0].data["error"] == (
        "Rate limit exceeded"
    )
    assert first[-1].type == AgentEventType.AGENT_END

    second = await run(agent, "second")
    assert second[-1].data["message"] == "back again"
    # No dangling assistant message from the failed turn.
    roles = [m["role"] for m in fake.requests[1]]
    assert roles == ["system", "user", "user"]


async def test_unexpected_exception_ends_the_run_cleanly(workspace):
    agent, _ = make_agent(workspace, [])

    async def boom(*args, **kwargs):
        raise RuntimeError("kaboom")
        yield  # pragma: no cover

    agent.client.chat_completions = boom

    events = await run(agent)

    assert "kaboom" in of_type(events, AgentEventType.AGENT_ERROR)[0].data["error"]
    assert events[-1].type == AgentEventType.AGENT_END


async def test_usage_is_summed_across_turns(workspace):
    usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    first = tool_turn(read_call("notes.txt"))
    first[-1].usage = usage
    agent, _ = make_agent(workspace, [first, text_turn("ok", usage=usage)])

    events = await run(agent)

    assert events[-1].data["usage"]["total_tokens"] == 30


async def test_close_releases_the_client(workspace):
    agent, fake = make_agent(workspace, [])

    async with agent:
        pass

    assert fake.closed
    assert agent.client is None


class WriteTool(Tool):
    name = "write_note"
    description = "Writes a note"
    kind = ToolKind.WRITE

    def __init__(self):
        self.ran = False

    @property
    def schema(self):
        return {"type": "object", "properties": {}}

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        self.ran = True
        return ToolResult.success_result("written")


def write_agent(workspace, confirm=None):
    tool = WriteTool()
    call = ToolCall(call_id="w", name="write_note", arguments="{}")
    agent, fake = make_agent(
        workspace, [tool_turn(call), text_turn("ok")], confirm=confirm
    )
    agent.tool_registry.register(tool)
    return agent, fake, tool


async def test_mutating_tool_is_denied_without_confirmation(workspace):
    agent, fake, tool = write_agent(workspace)

    await run(agent)

    assert not tool.ran
    assert "did not approve" in fake.requests[1][-1]["content"]


async def test_mutating_tool_respects_user_refusal(workspace):
    seen: list[ToolConfirmation] = []

    async def refuse(confirmation):
        seen.append(confirmation)
        return False

    agent, _, tool = write_agent(workspace, confirm=refuse)

    await run(agent)

    assert not tool.ran
    assert seen[0].tool_name == "write_note"


async def test_mutating_tool_runs_once_approved(workspace):
    async def approve(confirmation):
        return True

    agent, fake, tool = write_agent(workspace, confirm=approve)

    await run(agent)

    assert tool.ran
    assert fake.requests[1][-1]["content"] == "written"


async def test_read_tools_never_ask_for_confirmation(workspace):
    async def explode(confirmation):
        raise AssertionError("read_file should not need confirmation")

    agent, _ = make_agent(
        workspace,
        [tool_turn(read_call("notes.txt")), text_turn("ok")],
        confirm=explode,
    )

    events = await run(agent)

    assert of_type(events, AgentEventType.TOOL_CALL_COMPLETE)[0].data["success"]
