from pydantic import BaseModel, Field

from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from utils.paths import is_binary_file, is_within_directory, resolve_path
from utils.text import count_tokens, truncate_text


class ReadFileParams(BaseModel):
    path: str = Field(
        ...,
        description="Path to the file to read (relative to the pwd or absolute path inside the workspace)",
    )

    offset: int = Field(
        1,
        ge=1,
        description="Line number to start reading the file from (1-based). Defaults to 1.",
    )

    limit: int | None = Field(
        None,
        ge=1,
        description="Maximum number of lines to read. If not specified, reads entire file.",
    )


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read the contents of a text file. Returns the file content with line numbers prefixed to each line. Use this to inspect source code, configuration, logs, or documentation before editing or answering questions about it. Accepts a relative path (resolved against the working directory) or an absolute path inside the workspace; files outside the workspace cannot be read. For large files, use offset and limit to read specific portions. Cannot read binary files (images, executables, etc.)."
    kind = ToolKind.READ
    schema = ReadFileParams

    MAX_FILE_SIZE_MB = 10
    MAX_FILE_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024
    MAX_OUTPUT_TOKENS = 25000
    TOKENIZER_MODEL = "gpt-4"

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = ReadFileParams(**invocation.params)
        path = resolve_path(invocation.cwd, params.path)

        if not is_within_directory(path, invocation.cwd):
            return ToolResult.error_result(
                f"Access denied: {params.path} is outside the workspace "
                f"({invocation.cwd.resolve()}). Only files inside the workspace can be read."
            )

        if not path.exists():
            return ToolResult.error_result(f"File not found: {path}")

        if not path.is_file():
            return ToolResult.error_result(f"Path is not a file: {path}")

        file_size = path.stat().st_size
        file_size_mb = file_size / (1024 * 1024)

        if file_size > self.MAX_FILE_SIZE:
            return ToolResult.error_result(
                f"File too big ({file_size_mb:.1f}MB). "
                f"Maximum is {self.MAX_FILE_SIZE_MB}MB."
            )

        if is_binary_file(path):
            size_str = (
                f"{file_size_mb:.2f}MB" if file_size_mb >= 1 else f"{file_size} bytes"
            )
            return ToolResult.error_result(
                f"Cannot read binary file: {path.name} ({size_str}). "
                f"This tool only reads text files."
            )
        try:
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = path.read_text(encoding="latin-1")

            lines = content.splitlines()
            total_lines = len(lines)

            if total_lines == 0:
                return ToolResult.success_result(
                    output="File is empty.",
                    metadata={
                        "lines": 0,
                    },
                )

            start_idx = max(0, params.offset - 1)

            if params.limit is not None:
                end_idx = min(start_idx + params.limit, total_lines)
            else:
                end_idx = total_lines

            selected_lines = lines[start_idx:end_idx]
            formatted_lines = [
                f"{i:6}|{line}"
                for i, line in enumerate(selected_lines, start=start_idx + 1)
            ]

            output = "\n".join(formatted_lines)
            token_count = count_tokens(output, self.TOKENIZER_MODEL)

            truncated = False
            if token_count > self.MAX_OUTPUT_TOKENS:
                output = truncate_text(
                    output,
                    self.TOKENIZER_MODEL,
                    self.MAX_OUTPUT_TOKENS,
                    suffix=f"\n ...[truncated {total_lines} total lines]",
                )
                truncated = True
            metadata_lines = []

            # for eg. reading line 30 to 70 of 100
            if start_idx > 0 or end_idx < total_lines:
                metadata_lines.append(
                    f"Showing lines {start_idx + 1} - {end_idx} of {total_lines}"
                )

            if metadata_lines:
                header = " | ".join(metadata_lines) + "\n\n"
                output = header + output

            return ToolResult.success_result(
                output=output,
                truncated=truncated,
                metadata={
                    "path": str(path),
                    "total_lines": total_lines,
                    "shown_start": start_idx + 1,
                    "shown_end": end_idx,
                },
            )
        except Exception as e:  # noqa: BLE001
            return ToolResult.error_result(f"Failed to read file {e}")
