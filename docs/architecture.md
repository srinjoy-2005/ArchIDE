# ArchIDE — Architecture Overview

ArchIDE is a web-native visual IDE for building, inspecting, and compiling PyTorch (`nn.Module`) architectures—combining an interactive graph canvas with bi-directional PyTorch AST decompilation and non-destructive `archide.toml` workspace linking.

---

## 1. System Architecture & Data Flow

The application uses a separated Next.js frontend (`http://localhost:3000`) and Python FastAPI backend (`http://localhost:8001`).

```mermaid
flowchart LR
    UI["Web Canvas & Code Editor<br/>(Next.js + React Flow)"] -->|"GET /api/blocks"| Registry["Python Block Registry"]
    UI -->|"GET /api/state/load<br/>POST /api/state/save"| Storage["Scoped GraphStorage<br/>(archide.toml + graphs/)"]
    UI -->|"POST /api/compile<br/>POST /api/check"| Compiler["Compiler Engine<br/>(Kahn Sort + Shape Inference)"]
    Compiler -->|"bundle_linked_files"| Output["Linked .py (sync=true)<br/>or Virtual Preview Tab"]
    UI -->|"POST /api/decompile<br/>(PyTorch Source)"| Decompiler["PyTorchASTDecompiler<br/>+ AgentGraphCompiler"]
    Decompiler -->|"Mirrored .arch +<br/>[[links]] (sync=false)"| UI
```

---

## 2. Frontend (Next.js, React Flow, Zustand)

**Core State Philosophy (VFS vs Editor)**
- `src/lib/vfsStore.ts`: Manages filesystem folders/files, open tabs, node/edge graph states, `@var:` variables, active `workspacePath`, and parsed `archide.toml` configuration (`ArchConfig` via `src/lib/tomlConfig.ts`).
- `src/lib/editorStore.ts`: Manages UI state (active sidebar view, clipboard, edge routing mode, node shapes, and shape errors).

**Critical Rule: Uncontrolled Canvas State**
In `src/components/DnDCanvas.tsx`, `ReactFlow` operates in **uncontrolled mode** (`defaultNodes` / `defaultEdges`).
- Controlled state causes synchronization loops and drag latency with React Flow's internal spatial index.
- To modify nodes from outside the canvas (e.g., `PropertiesPanel`, `VariablesPanel`, or `Header`), you MUST use `useReactFlow().setNodes()` / `setEdges()`.
- A debounced `useEffect` in `DnDCanvas.tsx` saves structural graph changes to `/api/vfs/save` when session disk sync (`isSaving`) is enabled.

**Main Components**
- **`Header.tsx` & `WorkspaceModal.tsx`**: Orchestrates **Load** (native OS picker `/api/fs/pick` + directory browser `/api/fs/list`), **Save** (`/api/state/save`), **Check Shapes** (`/api/check`), and **Compile** (`/api/compile`).
- **`FileExplorer.tsx`**: Renders the workspace directory tree at root alongside `graphs/` and `archide.toml`, displaying `Config`, `Main`, `🔒` (`sync = false`), and `⚡` (`sync = true`) badges with 1-click sync toggling, link jumping, and unlink/link actions.
- **`CentralCodeEditor.tsx`**: Editable code surface for `.py` and `archide.toml` files, `Sync to Graph` (`Ctrl+Enter` → `/api/decompile`), link/protection controls, and `Link & Export .py…` for virtual `isPreview` tabs.
- **`BlockLibrary.tsx` & `RightPanel.tsx`**: Block palette (including custom modules and `[modules]` aliases from `archide.toml`) and the node `PropertiesPanel` inspector.

---

## 3. Backend (FastAPI, Compiler, Storage)

**Configuration (`backend/config.py`)**
- Uses Python's stdlib `tomllib` to parse and serialize `archide.toml` (`[project]`, `[directories]`, `[[links]]`, `[modules]`).

**Safe Scoped Storage (`backend/storage.py`)**
- `load_vfs_state(src_dir)` prunes ignored/hidden directories (`.git`, `.venv`, `node_modules`, `__pycache__`, `.next`, etc.) and loads only `archide.toml`, `*.arch`, and `*.py` files under `2 MB`.
- `save_vfs_state(dest_dir, files)` writes **only**:
  1. `<root>/archide.toml`
  2. `<root>/<graphs_dir>/**/*.arch` (pruning deleted `.arch` files strictly inside `graphs_dir`)
  3. `<root>/<link.python>` **only** for `[[links]]` where `sync == True`.
- Unrelated repo files, unlinked `.py` files, and protected (`sync == False`) `.py` files are never overwritten or deleted.

**Block Registry (`backend/registry.py` & `backend/blocks/`)**
- Authoritative source for block schemas, ports, defaults, and `is_functional` behavior.

**PyTorch Compiler (`backend/compiler.py`)**
1. **Topological Sorting (Kahn's Algorithm)**: Sorts nodes per module and across submodule graphs (`topological_sort_graphs`), raising `ValueError` on cycles.
2. **Static Shape Inference**: Dual-evaluation pass substituting `@var:` expressions to propagate tensor shapes and catch mismatches (`ShapeError` → HTTP `422`).
3. **Code Construction & Link Bundling**: Emits `nn.Module` classes and uses `bundle_linked_files()` to combine a link's primary graph and its `subgraphs`/unlinked dependencies into a single Python module keyed by `link["python"]`.
