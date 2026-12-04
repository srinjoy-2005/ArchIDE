# ArchiDE

A modern, web-native visual IDE for designing, inspecting, and compiling PyTorch (`nn.Module`) architectures—with bi-directional AST decompilation, static shape inference, and non-destructive workspace linking.

---

## Key Capabilities

- **Visual Graph Canvas**: Uncontrolled React Flow canvas (`DnDCanvas.tsx`) with custom submodules, orthogonal/bezier tensor edges, dynamic `@var:` bindings (`init_param` and `local_const`), and dual-evaluation static shape inference (`/api/check`).
- **Bi-Directional PyTorch AST Decompiler**: Edit or inspect `.py` models in `CentralCodeEditor.tsx` and hit **Sync to Graph** (`Ctrl+Enter`) to decompile multi-class `nn.Module` architectures into `.arch` graphs and Agentic IR (`.ir.json`).
- **Custom Workspace Loader (`Load` / `Save`)**: Open any local ML repository or `ArchIDE/workspace` via the directory picker modal (`/api/fs/pick`, `/api/fs/list`). Heavy/hidden directories (`.git`, `.venv`, `node_modules`, `__pycache__`, `.next`, etc.) and files over 2 MB are skipped automatically.
- **Non-Destructive `archide.toml` Link & Protection Model**:
  - Decompiling a `.py` file mirrors its path under `graphs/` and creates a `[[links]]` entry in `archide.toml` with **`sync = false` (`🔒 Protected`)** by default.
  - Compiling **unlinked** or **protected** graphs renders generated PyTorch code in an in-memory `[Preview]` tab without overwriting user scripts on disk.
  - Clicking the `🔒` badge toggles **`sync = true` (`⚡ Live Synced`)** so **Compile** and **Save** bundle multi-class graphs directly back to the linked `.py` target.

---

## Quick Start

ArchiDE runs a Next.js frontend (`http://localhost:3000`) alongside a FastAPI backend (`http://localhost:8001`).

### Option 1: One-Command Launch
- **Windows**: `run.bat`
- **macOS / Linux**: `./run.sh`

### Option 2: Manual Setup

1. **Start the Python Backend** *(Python 3.11+ required for `tomllib`; PyTorch required for model execution/benchmark suites)*:
   ```bash
   cd backend
   pip install -r requirements.txt
   # Plus torch if running model roundtrip tests: pip install torch
   python main.py
   ```
   *Runs on `http://localhost:8001`.*

2. **Start the Next.js Frontend**:
   ```bash
   npm install
   npm run dev
   ```
   *Runs on `http://localhost:3000`.*

---

## Workspace Configuration (`archide.toml`) & Link Model

Each workspace root uses `archide.toml` to declare the entry graph, graph directory, explicit `.py` ↔ `.arch` links, and reusable module aliases:

```toml
[project]
name = "workspace"
entry_graph = "graphs/main.arch"

[directories]
graphs_dir = "graphs"

[[links]]
id = "link_main"
python = "main.py"
arch = "graphs/main.arch"
subgraphs = []
sync = false

[modules]
# optional alias = "graphs/shared/attention.arch"
```

| State | Behavior on **Compile** | Behavior on **Save** |
| :--- | :--- | :--- |
| **Unlinked `.py` / non-code repo files** | Untouched | Never overwritten or pruned |
| **Unlinked `.arch`** | Opens in-memory `[Preview]` tab | Saved under `graphs_dir` |
| **Linked (`sync = false`, `🔒 Protected`)** | Opens `[Preview]` tab; `.py` stays untouched | Saves `archide.toml` & `graphs_dir/*.arch` only |
| **Linked (`sync = true`, `⚡ Live Synced`)** | Updates linked `.py` in VFS (and disk if saving) | Writes `archide.toml`, `graphs_dir/*.arch`, and synced `.py` |

---

## Testing & Verification

```bash
# Frontend TypeScript check
npx tsc --noEmit

# Frontend production build
npm run build

# Backend test suite
python -m pytest backend/tests/
```

For headless IR/decompiler CLI workflows, see [Model Decompilation Documentation](docs/decompilation.md).

---

## Documentation & Agent Guidelines

> **IMPORTANT**: Read [`AGENTS.md`](AGENTS.md) and the docs under [`docs/`](docs/) before making architectural changes.

- **[Documentation Index](docs/index.md)**: Central directory for architecture, contracts, ADRs, roadmaps, and daily changelogs.
- **[Architecture Overview](docs/architecture.md)**: System map, uncontrolled React Flow state model, compiler pipeline, and safe workspace persistence.
- **[API & Registry Contracts](docs/contracts.md)**: `archide.toml` schema and FastAPI endpoint contracts.
- **[Decompilation & IR Guide](docs/decompilation.md)**: PyTorch AST decompiler, Agentic IR (`.ir.json`), and CLI scripts.
- **[Release Delivery Plan](docs/release/README.md)**: MVP delivery milestones and acceptance criteria (Ref #29).
- **[Agent Instructions](AGENTS.md)**: Guardrails, test gates, and GitHub Issue workflow.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend Framework** | Next.js (App Router), Tailwind CSS |
| **Visual Canvas** | React Flow (`@xyflow/react`) |
| **State Management** | Zustand (`vfsStore`, `editorStore`) |
| **Backend API** | Python 3.13, FastAPI, Pydantic, `tomllib` |
| **Code Generation & Decompilation** | Kahn's Topological Sort, Dual-Eval Shape Inference, PyTorch AST Decompiler |
| **Target Output** | PyTorch (`nn.Module`) |

## License
MIT
