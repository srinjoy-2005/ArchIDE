from __future__ import annotations

import re
import tomllib
from typing import Dict, List, Any
from pydantic import BaseModel, Field


def normalize_rel_path(path: str) -> str:
    """Normalize a workspace-relative path to clean forward slashes without leading './' or '/'."""
    if not path:
        return ""
    cleaned = str(path).replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    # Collapse duplicate slashes
    cleaned = re.sub(r"/+", "/", cleaned)
    return cleaned


class ArchLink(BaseModel):
    id: str
    python: str
    arch: str
    subgraphs: List[str] = Field(default_factory=list)
    sync: bool = False


class ArchConfig(BaseModel):
    project_name: str = "workspace"
    entry_graph: str = "graphs/main.arch"
    graphs_dir: str = "graphs"
    links: List[ArchLink] = Field(default_factory=list)
    modules: Dict[str, str] = Field(default_factory=dict)


def _toml_quote(val: str) -> str:
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_key(key: str) -> str:
    if re.match(r"^[A-Za-z0-9_-]+$", key):
        return key
    return _toml_quote(key)


def parse_archide_toml(toml_str: str, default_name: str = "workspace") -> ArchConfig:
    """Parse archide.toml text into a normalized ArchConfig."""
    if not toml_str or not toml_str.strip():
        return ArchConfig(project_name=default_name)

    try:
        raw: Dict[str, Any] = tomllib.loads(toml_str)
    except Exception:
        return ArchConfig(project_name=default_name)

    project = raw.get("project") if isinstance(raw.get("project"), dict) else {}
    directories = raw.get("directories") if isinstance(raw.get("directories"), dict) else {}
    raw_links = raw.get("links") if isinstance(raw.get("links"), list) else []
    raw_modules = raw.get("modules") if isinstance(raw.get("modules"), dict) else {}

    graphs_dir = normalize_rel_path(directories.get("graphs_dir") or "graphs") or "graphs"
    graphs_dir = graphs_dir.rstrip("/")

    entry_graph = normalize_rel_path(project.get("entry_graph") or f"{graphs_dir}/main.arch")
    if entry_graph and not entry_graph.endswith(".arch"):
        entry_graph = f"{entry_graph}.arch"

    project_name = str(project.get("name") or default_name).strip() or default_name

    links: List[ArchLink] = []
    for idx, item in enumerate(raw_links):
        if not isinstance(item, dict):
            continue
        py_path = normalize_rel_path(item.get("python", ""))
        arch_path = normalize_rel_path(item.get("arch", ""))
        if not py_path or not arch_path:
            continue
        link_id = str(item.get("id") or f"link_{idx + 1}").strip()
        raw_subs = item.get("subgraphs") if isinstance(item.get("subgraphs"), list) else []
        subgraphs = [normalize_rel_path(s) for s in raw_subs if normalize_rel_path(s)]
        sync_flag = bool(item.get("sync", False))
        links.append(
            ArchLink(
                id=link_id,
                python=py_path,
                arch=arch_path,
                subgraphs=subgraphs,
                sync=sync_flag,
            )
        )

    modules: Dict[str, str] = {}
    for k, v in raw_modules.items():
        if isinstance(k, str) and isinstance(v, str):
            norm_v = normalize_rel_path(v)
            if norm_v:
                modules[k.strip()] = norm_v

    return ArchConfig(
        project_name=project_name,
        entry_graph=entry_graph or f"{graphs_dir}/main.arch",
        graphs_dir=graphs_dir,
        links=links,
        modules=modules,
    )


def serialize_archide_toml(config: ArchConfig) -> str:
    """Serialize an ArchConfig into deterministic, human-readable TOML."""
    graphs_dir = normalize_rel_path(config.graphs_dir).rstrip("/") or "graphs"
    entry_graph = normalize_rel_path(config.entry_graph) or f"{graphs_dir}/main.arch"

    lines: List[str] = [
        "[project]",
        f"name = {_toml_quote(config.project_name or 'workspace')}",
        f"entry_graph = {_toml_quote(entry_graph)}",
        "",
        "[directories]",
        f"graphs_dir = {_toml_quote(graphs_dir)}",
    ]

    for link in config.links:
        lines.append("")
        lines.append("[[links]]")
        lines.append(f"id = {_toml_quote(link.id)}")
        lines.append(f"python = {_toml_quote(normalize_rel_path(link.python))}")
        lines.append(f"arch = {_toml_quote(normalize_rel_path(link.arch))}")
        subs = ", ".join(_toml_quote(normalize_rel_path(s)) for s in link.subgraphs if normalize_rel_path(s))
        lines.append(f"subgraphs = [{subs}]")
        lines.append(f"sync = {'true' if link.sync else 'false'}")

    if config.modules:
        lines.append("")
        lines.append("[modules]")
        for alias, target in sorted(config.modules.items()):
            lines.append(f"{_toml_key(alias)} = {_toml_quote(normalize_rel_path(target))}")

    lines.append("")
    return "\n".join(lines)
