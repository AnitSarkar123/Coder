from pathlib import Path
import os


class WorkspacePathError(ValueError):
    pass


def resolve_path(
    base: str | Path,
    path: str | Path,
    *,
    workspace_only: bool = False,
) -> Path:
    path = Path(path)
    if not workspace_only:
        if path.is_absolute():
            return path.resolve()

        return Path(base).resolve() / path

    workspace = Path(base).resolve()
    candidate = path if path.is_absolute() else workspace / path
    candidate = Path(os.path.abspath(candidate))

    try:
        relative_path = candidate.relative_to(workspace)
    except ValueError as error:
        raise WorkspacePathError(
            f"Path is outside the configured workspace: {path}"
        ) from error

    current = workspace
    for part in relative_path.parts:
        current = current / part
        if current.is_symlink():
            raise WorkspacePathError(
                f"Sandboxed file tools do not follow symlinks: {path}"
            )

    resolved = candidate.resolve()
    if not resolved.is_relative_to(workspace):
        raise WorkspacePathError(
            f"Path is outside the configured workspace: {path}"
        )
    return resolved


def display_path_rel_to_cwd(path: str, cwd: Path | None) -> str:
    try:
        p = Path(path)
    except Exception:
        return path

    if cwd:
        try:
            return str(p.relative_to(cwd))
        except ValueError:
            pass

    return str(p)


def ensure_parent_directory(path: str | Path) -> Path:
    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def is_binary_file(path: str | Path) -> bool:
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
            return b"\x00" in chunk
    except (OSError, IOError):
        return False