from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any

import yaml

from utils.paths import WorkspacePathError, resolve_path

logger = logging.getLogger(__name__)

MAX_SKILL_FILE_BYTES = 100 * 1024
SKILL_NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")


class SkillError(ValueError):
    pass


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    path: Path


@dataclass(frozen=True)
class LoadedSkill:
    name: str
    description: str
    instructions: str


def discover_skills(workspace: Path) -> list[SkillInfo]:
    workspace = Path(workspace).resolve()
    try:
        skills_root = resolve_path(
            workspace,
            ".agents/skills",
            workspace_only=True,
        )
    except WorkspacePathError as error:
        logger.warning("Cannot scan skills directory: %s", error)
        return []

    if not skills_root.is_dir():
        return []

    try:
        skill_dirs = sorted(skills_root.iterdir())
    except OSError as error:
        logger.warning("Cannot list skills directory %s: %s", skills_root, error)
        return []

    skills = []
    seen_names = set()
    for skill_dir in skill_dirs:
        if skill_dir.is_symlink() or not skill_dir.is_dir():
            continue

        skill_path = skill_dir / "SKILL.md"
        if not skill_path.is_file():
            continue

        try:
            skill_path = resolve_path(
                workspace,
                skill_path,
                workspace_only=True,
            )
            info, _ = _read_skill(skill_path)
        except (OSError, UnicodeError, SkillError, yaml.YAMLError) as error:
            logger.warning("Ignoring invalid skill at %s: %s", skill_path, error)
            continue

        if skill_dir.name != info.name:
            logger.warning(
                "Ignoring skill at %s: frontmatter name must match its directory",
                skill_path,
            )
            continue
        if info.name in seen_names:
            logger.warning("Ignoring duplicate skill name: %s", info.name)
            continue

        seen_names.add(info.name)
        skills.append(info)

    return skills


def load_skill(workspace: Path, name: str) -> LoadedSkill:
    if not SKILL_NAME_PATTERN.fullmatch(name):
        raise SkillError(f"Invalid skill name: {name}")

    skill = next(
        (info for info in discover_skills(workspace) if info.name == name),
        None,
    )
    if skill is None:
        raise SkillError(f"Skill not found: {name}")

    try:
        info, instructions = _read_skill(skill.path)
    except (OSError, UnicodeError, SkillError, yaml.YAMLError) as error:
        raise SkillError(f"Could not read skill '{name}': {error}") from error

    return LoadedSkill(info.name, info.description, instructions)


def _read_skill(path: Path) -> tuple[SkillInfo, str]:
    with path.open("rb") as skill_file:
        content = skill_file.read(MAX_SKILL_FILE_BYTES + 1)
    if len(content) > MAX_SKILL_FILE_BYTES:
        raise SkillError(
            f"Skill file exceeds the {MAX_SKILL_FILE_BYTES}-byte limit: {path}"
        )

    text = content.decode("utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillError(f"Missing YAML frontmatter: {path}")

    try:
        end = next(
            index
            for index, line in enumerate(lines[1:], 1)
            if line.strip() == "---"
        )
    except StopIteration as error:
        raise SkillError(f"Unclosed YAML frontmatter: {path}") from error

    metadata: Any = yaml.safe_load("\n".join(lines[1:end]))
    if not isinstance(metadata, dict):
        raise SkillError(f"Skill frontmatter must be a YAML mapping: {path}")

    name = metadata.get("name")
    description = metadata.get("description")
    if not isinstance(name, str) or not SKILL_NAME_PATTERN.fullmatch(name):
        raise SkillError(f"Skill frontmatter has an invalid name: {path}")
    if not isinstance(description, str) or not description.strip():
        raise SkillError(f"Skill frontmatter needs a description: {path}")
    if len(description) > 1024:
        raise SkillError(f"Skill description exceeds 1024 characters: {path}")

    instructions = "\n".join(lines[end + 1 :]).strip()
    if not instructions:
        raise SkillError(f"Skill has no instructions: {path}")

    return SkillInfo(name, description.strip(), path), instructions
