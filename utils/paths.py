from pathlib import Path


def resolve_path(base: str | Path, path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    # resolve() the joined path so `..` segments and symlinks are normalised
    return (Path(base).resolve() / path).resolve()


def is_within_directory(path: str | Path, directory: str | Path) -> bool:
    """True if `path` (after resolving symlinks and `..`) is inside `directory`."""
    return Path(path).resolve().is_relative_to(Path(directory).resolve())


def is_binary_file(path: str | Path) -> bool:
    try:
        with open(path, "rb") as f:
            # checking for null bytes in first 8 kilobytes
            chunk = f.read(8192)
            # if present then return `True`` it is a binary file
            return b"\x00" in chunk
    except OSError:
        return False
