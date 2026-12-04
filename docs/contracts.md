# ArchIDE — API & Registry Contracts

This document defines the configuration schema and REST API boundaries between the ArchIDE frontend and Python backend.

---

## 1. Workspace Configuration (`archide.toml`)

Parsed by `backend/config.py` (`tomllib`) and `src/lib/tomlConfig.ts`.

```toml
[project]
name = "MyProject"
entry_graph = "graphs/main.arch"

[directories]
graphs_dir = "graphs"

[[links]]
id = "link_backbone"
python = "src/models/backbone.py"
arch = "graphs/src/models/backbone.arch"
subgraphs = ["graphs/src/models/modules/resblock.arch"]
sync = false

[modules]
attention = "graphs/shared/attention.arch"
```

- `[[links]].sync = false` (**Protected**): Compiling writes code to an in-memory preview tab; `Save` and `Compile` do not overwrite `python`.
- `[[links]].sync = true` (**Live Synced**): `Compile` bundles the graph + `subgraphs` into `python` in VFS, and `Save` / `write_to_disk` writes it to disk.

---

## 2. Block Registry Specification

Blocks are defined in `backend/blocks/` inheriting from `Block` and registered via `@register_block(category="...")`.

- **`GET /api/blocks`**: Returns `List[BlockDef]` (`id`, `name`, `category`, `color`, `is_functional`, `inputs`, `outputs`, `params`).
- **`GET /api/blocks/{block_id}/docs`**: Returns block documentation (`intro`, `details`).

---

## 3. Compiler & Shape Inference Endpoints

- **`POST /api/compile`** (`CompileRequest` in `backend/models.py`):
  - Accepts `main_graph_id`, `graphs`, `file_paths`, `scope` (`"all" | "active"`), `active_graph_id`, `fail_fast`, `write_to_disk`, `output_dir`, `workspace_dir`, `links`, and `modules`.
  - Returns `{ "files": {...}, "linked_files": {...}, "node_shapes": {...}, "node_params": {...} }`.
  - Writes `.py` files to disk **only** when `write_to_disk == true` and the corresponding link has `sync == true`.
  - Returns HTTP `422` (`ShapeMismatch`) with structured `errors` + partial `node_shapes` on shape errors, or `400` on cycles/invalid graph definitions.

- **`POST /api/check`** (`CheckRequest`):
  - Runs `shape_inference_multi_graph` without codegen; accepts `workspace_dir` and `modules` to resolve missing submodules.

- **`POST /api/decompile`** (`DecompileRequest` → `DecompileResponse`):
  - Accepts `code`, `file_name`, `validate_graph`, `rel_path`, and `workspace_dir`.
  - When `rel_path` is provided (e.g. `"src/models/net.py"`), mirrors the directory prefix under `graphs_dir` (`primary_arch_path = "graphs/src/models/net.arch"`, `subgraph_arch_paths = [...]`) and prefixes `custom_module_id` references accordingly.

---

## 4. Workspace Persistence & Filesystem Endpoints

- **`GET /api/state/load?dir=...`**: Safely loads `archide.toml`, `*.arch`, and `*.py` (skipping `.git`, `.venv`, `node_modules`, `__pycache__`, `.next`, etc. and files > `2 MB`). Returns `{ ok, root, config, files, graphs, python }`.
- **`POST /api/state/save`**: Persists `archide.toml`, `graphs_dir/**/*.arch` (pruning deleted `.arch` files only inside `graphs_dir`), and `sync == true` linked `.py` files. Never deletes or overwrites unrelated repo files or protected `.py` scripts.
- **`GET /api/fs/default`**: Returns the default `ArchIDE/workspace` path and name.
- **`GET /api/fs/list?path=...`**: Lists subdirectories, drives, `has_toml`, and `.py`/`.arch` counts for the in-app directory picker modal.
- **`POST /api/fs/pick`**: Opens a native OS folder selection dialog on desktop local backends.
