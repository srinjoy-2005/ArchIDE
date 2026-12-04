import os
import json
from pathlib import Path
from typing import Dict, Any, Optional

from config import ArchConfig, parse_archide_toml, serialize_archide_toml, normalize_rel_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE_ROOT = PROJECT_ROOT / "workspace"
WORKSPACE_DIR = DEFAULT_WORKSPACE_ROOT / "graphs"

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".next",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".agents",
    ".vscode",
    ".idea",
}

MAX_FILE_BYTES = 2 * 1024 * 1024


def resolve_dir(dir_path: str) -> Path:
    p = Path(dir_path)
    if p.is_absolute():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


class GraphStorage:
    def __init__(self, workspace_dir: Optional[Path] = None):
        if workspace_dir is not None:
            self.workspace_dir = Path(workspace_dir).resolve()
            self.workspace_root = self.workspace_dir.parent
        else:
            self.workspace_root = DEFAULT_WORKSPACE_ROOT
            self.workspace_dir = WORKSPACE_DIR

    def get_all_graphs(self) -> Dict[str, Any]:
        """Recursively finds all .arch files in active workspace_dir and returns dict mapping relative path -> content."""
        files = {}
        if os.path.exists(self.workspace_dir):
            for filepath in self.workspace_dir.rglob("*.arch"):
                rel_path = filepath.relative_to(self.workspace_dir)
                file_id = str(rel_path.with_suffix("")).replace("\\", "/")
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        files[file_id] = json.load(f)
                except Exception:
                    pass
        return files

    def save_graph(self, file_id: str, content: Dict[str, Any]) -> bool:
        """Saves a single graph file inside active workspace_dir. Returns True if successful."""
        try:
            clean_id = normalize_rel_path(file_id)
            if clean_id.endswith(".arch"):
                clean_id = clean_id[:-5]
            filepath = self.workspace_dir / f"{clean_id}.arch"
            os.makedirs(filepath.parent, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(content, f, indent=2)
            return True
        except Exception as e:
            print(f"Failed to save {file_id}: {e}")
            return False

    def get_graph_mtimes(self) -> Dict[str, float]:
        """Returns a dict of relative paths to their last modified timestamp."""
        mtimes = {}
        if os.path.exists(self.workspace_dir):
            for filepath in self.workspace_dir.rglob("*.arch"):
                rel_path = str(filepath.relative_to(self.workspace_dir)).replace("\\", "/")
                try:
                    mtimes[rel_path] = os.path.getmtime(filepath)
                except FileNotFoundError:
                    pass
        return mtimes

    def read_graph(self, rel_path: str) -> Dict[str, Any]:
        """Reads a graph by its exact relative file path (including .arch)."""
        filepath = self.workspace_dir / rel_path
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_config_for_root(self, root_dir: Path) -> ArchConfig:
        """Reads archide.toml from root_dir if present, otherwise returns default ArchConfig."""
        toml_path = root_dir / "archide.toml"
        if toml_path.is_file():
            try:
                return parse_archide_toml(toml_path.read_text(encoding="utf-8"), default_name=root_dir.name)
            except Exception:
                pass
        return ArchConfig(project_name=root_dir.name)

    def load_vfs_state(self, src_dir: str) -> Dict[str, Any]:
        """
        Safely scans src_dir for archide.toml, *.arch, and *.py files.
        Skips heavy/hidden directories and oversized files. Never writes to disk.
        """
        src = resolve_dir(src_dir)
        if not src.exists() or not src.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {src_dir}")

        toml_path = src / "archide.toml"
        has_toml = toml_path.is_file()
        config = self.load_config_for_root(src)
        graphs_prefix = normalize_rel_path(config.graphs_dir).rstrip("/") + "/"

        files: Dict[str, Any] = {}
        for root, dirs, filenames in os.walk(src):
            # Prune heavy or hidden directories in-place before descending
            dirs[:] = [
                d for d in sorted(dirs)
                if d not in IGNORED_DIRS and not d.startswith(".")
            ]
            root_path = Path(root)

            for fname in sorted(filenames):
                if fname.startswith(".") or fname == "archide_builder.py":
                    continue

                fpath = root_path / fname
                rel_path = normalize_rel_path(str(fpath.relative_to(src)))

                is_toml = rel_path == "archide.toml"
                is_py = fname.endswith(".py")
                is_arch = fname.endswith(".arch") and (
                    rel_path.startswith(graphs_prefix) or "/" not in rel_path
                )
                if not (is_toml or is_py or is_arch):
                    continue

                try:
                    if fpath.stat().st_size > MAX_FILE_BYTES:
                        continue
                    if is_arch:
                        with open(fpath, "r", encoding="utf-8") as f:
                            files[rel_path] = json.load(f)
                    else:
                        with open(fpath, "r", encoding="utf-8") as f:
                            files[rel_path] = f.read()
                except Exception:
                    pass

        # If archide.toml wasn't on disk, synthesize an in-memory default without writing to disk
        if not has_toml:
            arch_keys = sorted(k for k in files if k.endswith(".arch"))
            if f"{config.graphs_dir}/main.arch" in arch_keys:
                config.entry_graph = f"{config.graphs_dir}/main.arch"
            elif arch_keys:
                config.entry_graph = arch_keys[0]
            files["archide.toml"] = serialize_archide_toml(config)

        self.workspace_root = src
        self.workspace_dir = src / config.graphs_dir

        return {
            "root": str(src).replace("\\", "/"),
            "files": files,
            "config": config.model_dump(),
        }

    def save_vfs_state(self, dest_dir: str, files: Dict[str, Any]) -> str:
        """
        Safely saves ArchIDE-managed state to dest_dir without touching unrelated repo files
        or unlinked/protected (sync=False) Python scripts.

        Writes:
          1. archide.toml
          2. .arch files under graphs_dir (and prunes deleted .arch files ONLY inside graphs_dir)
          3. .py files ONLY for [[links]] where sync == True
        """
        dest = resolve_dir(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)

        normalized_files: Dict[str, Any] = {
            normalize_rel_path(k): v for k, v in (files or {}).items() if normalize_rel_path(k)
        }

        raw_toml = normalized_files.get("archide.toml")
        if isinstance(raw_toml, str) and raw_toml.strip():
            config = parse_archide_toml(raw_toml, default_name=dest.name)
        else:
            config = self.load_config_for_root(dest)
            normalized_files["archide.toml"] = serialize_archide_toml(config)

        graphs_dir_rel = normalize_rel_path(config.graphs_dir).rstrip("/") or "graphs"
        graphs_prefix = f"{graphs_dir_rel}/"
        graphs_root = dest / graphs_dir_rel

        # Only .py targets explicitly opted into live sync can be written by Save
        synced_py_paths = {
            normalize_rel_path(link.python)
            for link in config.links
            if link.sync and normalize_rel_path(link.python)
        }

        expected_arch_rel_paths = {
            rel_path
            for rel_path in normalized_files
            if rel_path.endswith(".arch") and rel_path.startswith(graphs_prefix)
        }

        # 1. Safe Prune: ONLY prune deleted .arch files inside graphs_root
        if graphs_root.exists():
            for root, dirs, filenames in os.walk(graphs_root, topdown=False):
                root_path = Path(root)
                try:
                    if any(part.startswith(".") for part in root_path.relative_to(graphs_root).parts):
                        continue
                except ValueError:
                    continue

                for fname in filenames:
                    if fname.startswith(".") or not fname.endswith(".arch"):
                        continue
                    fpath = root_path / fname
                    rel_path = normalize_rel_path(str(fpath.relative_to(dest)))
                    if rel_path not in expected_arch_rel_paths:
                        try:
                            fpath.unlink()
                        except Exception as e:
                            print(f"Failed to remove deleted graph {fpath}: {e}")

                if root_path != graphs_root:
                    try:
                        if not any(root_path.iterdir()):
                            root_path.rmdir()
                    except Exception:
                        pass

        # 2. Write archide.toml
        toml_out = dest / "archide.toml"
        with open(toml_out, "w", encoding="utf-8") as f:
            toml_content = normalized_files["archide.toml"]
            f.write(toml_content if isinstance(toml_content, str) else serialize_archide_toml(config))

        # 3. Write .arch files under graphs_dir and synced .py files ONLY
        for rel_path, content in normalized_files.items():
            if rel_path == "archide.toml":
                continue

            is_managed_arch = rel_path.endswith(".arch") and rel_path.startswith(graphs_prefix)
            is_synced_py = rel_path.endswith(".py") and rel_path in synced_py_paths
            if not (is_managed_arch or is_synced_py):
                continue

            fpath = dest / rel_path
            fpath.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, (dict, list)):
                with open(fpath, "w", encoding="utf-8") as f:
                    json.dump(content, f, indent=2)
            else:
                with open(fpath, "w", encoding="utf-8") as f:
                    f.write(str(content) if content is not None else "")

        self.workspace_root = dest
        self.workspace_dir = graphs_root
        return str(dest)


# Singleton instance for the application
storage = GraphStorage()
