import os

import pytest

from tools.builtin.read_file import ReadFileTool
from tools.registry import create_default_registry
from utils.paths import is_binary_file, is_within_directory, resolve_path


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "hello.txt").write_text("one\ntwo\nthree\nfour\n")
    return root


async def read(workspace, **params):
    return await create_default_registry().invoke("read_file", params, workspace)


async def test_reads_file_with_line_numbers(workspace):
    result = await read(workspace, path="hello.txt")

    assert result.success, result.error
    assert result.output.splitlines() == [
        "     1|one",
        "     2|two",
        "     3|three",
        "     4|four",
    ]


async def test_offset_and_limit(workspace):
    result = await read(workspace, path="hello.txt", offset=2, limit=2)

    assert result.success, result.error
    assert "Showing lines 2 - 3 of 4" in result.output
    assert "     2|two" in result.output
    assert "     3|three" in result.output
    assert "one" not in result.output
    assert "four" not in result.output


async def test_empty_file(workspace):
    (workspace / "empty.txt").write_text("")

    result = await read(workspace, path="empty.txt")

    assert result.success
    assert result.output == "File is empty."


async def test_missing_file(workspace):
    result = await read(workspace, path="nope.txt")

    assert not result.success
    assert "File not found" in result.error


async def test_directory_is_rejected(workspace):
    (workspace / "sub").mkdir()

    result = await read(workspace, path="sub")

    assert not result.success
    assert "not a file" in result.error


async def test_binary_file_is_rejected(workspace):
    (workspace / "blob.bin").write_bytes(b"\x89PNG\x00\x01")

    result = await read(workspace, path="blob.bin")

    assert not result.success
    assert "binary" in result.error


async def test_invalid_params_are_reported(workspace):
    result = await read(workspace, path="hello.txt", offset=0)

    assert not result.success
    assert "Invalid parameters" in result.error
    assert "offset" in result.error


async def test_missing_required_param(workspace):
    result = await read(workspace)

    assert not result.success
    assert "path" in result.error


@pytest.mark.parametrize(
    "path",
    ["../secret.txt", "sub/../../secret.txt"],
)
async def test_relative_escape_is_denied(workspace, path):
    (workspace.parent / "secret.txt").write_text("top secret")
    (workspace / "sub").mkdir()

    result = await read(workspace, path=path)

    assert not result.success
    assert "outside the workspace" in result.error
    assert "top secret" not in result.output


async def test_absolute_path_outside_is_denied(workspace):
    secret = workspace.parent / "secret.txt"
    secret.write_text("top secret")

    result = await read(workspace, path=str(secret))

    assert not result.success
    assert "outside the workspace" in result.error


async def test_absolute_path_inside_is_allowed(workspace):
    result = await read(workspace, path=str(workspace / "hello.txt"))

    assert result.success, result.error


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
async def test_symlink_pointing_outside_is_denied(workspace):
    secret = workspace.parent / "secret.txt"
    secret.write_text("top secret")
    (workspace / "link.txt").symlink_to(secret)

    result = await read(workspace, path="link.txt")

    assert not result.success
    assert "outside the workspace" in result.error


async def test_unknown_tool(workspace):
    result = await create_default_registry().invoke("nope", {}, workspace)

    assert not result.success
    assert "Unknown tool" in result.error


def test_tool_schema_is_openai_compatible():
    schema = ReadFileTool().to_openai_schema()

    assert schema["name"] == "read_file"
    assert schema["parameters"]["type"] == "object"
    assert schema["parameters"]["required"] == ["path"]
    assert set(schema["parameters"]["properties"]) == {"path", "offset", "limit"}


def test_resolve_path_normalises_dot_dot(tmp_path):
    assert resolve_path(tmp_path, "a/../b.txt") == (tmp_path / "b.txt").resolve()


def test_is_within_directory(tmp_path):
    assert is_within_directory(tmp_path / "a" / "b", tmp_path)
    assert is_within_directory(tmp_path, tmp_path)
    assert not is_within_directory(tmp_path.parent, tmp_path)


def test_is_binary_file(tmp_path):
    text = tmp_path / "t.txt"
    text.write_text("plain")
    binary = tmp_path / "b.bin"
    binary.write_bytes(b"a\x00b")

    assert not is_binary_file(text)
    assert is_binary_file(binary)
    assert not is_binary_file(tmp_path / "missing")
