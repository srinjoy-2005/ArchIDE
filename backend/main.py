from fastapi import HTTPException, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from pathlib import Path
import asyncio
import json
import os
import posixpath

from models import (
    BlockDef,
    CompileRequest,
    CheckRequest,
    DecompileRequest,
    DecompileResponse,
    Node,
    NodeData,
    Edge,
    ArchVariableModel,
    GraphData,
)
from blocks import get_all_block_defs
from compiler import (
    topological_sort,
    generate_pytorch_code,
    shape_inference_pass,
    bundle_linked_files,
    ShapeError,
)
from config import normalize_rel_path
from storage import (
    storage,
    resolve_dir,
    PROJECT_ROOT,
    DEFAULT_WORKSPACE_ROOT,
    IGNORED_DIRS,
)


def print_payloads(req_model, resp_dict):
    print("\n\033[96m--- INCOMING PAYLOAD ---")
    print(json.dumps(req_model.model_dump(), indent=2))
    print("------------------------\033[0m\n")
    print("\n\033[92m--- OUTGOING PAYLOAD ---")
    print(json.dumps(resp_dict, indent=2))
    print("------------------------\033[0m\n")


def _resolve_workspace_paths(workspace_dir: Optional[str]) -> tuple[Path, Path, str]:
    """Resolve (ws_root, graphs_root, graphs_dir_rel) for a request."""
    ws_root = resolve_dir(workspace_dir) if workspace_dir else storage.workspace_root
    cfg = storage.load_config_for_root(ws_root)
    graphs_dir_rel = normalize_rel_path(cfg.graphs_dir).rstrip("/") or "graphs"
    return ws_root, ws_root / graphs_dir_rel, graphs_dir_rel


def _load_missing_submodules(
    graphs: Dict[str, GraphData],
    file_paths: Dict[str, str],
    graphs_root: Path,
    graphs_dir_rel: str,
    modules_map: Optional[Dict[str, str]] = None,
) -> None:
    """Load missing custom_module dependencies from graphs_root or [modules] aliases."""
    if not graphs_root.exists():
        return

    modules_map = modules_map or {}
    graphs_prefix = f"{graphs_dir_rel}/"
    queue = list(graphs.keys())

    while queue:
        gid = queue.pop(0)
        g = graphs.get(gid)
        if not g:
            continue
        for n in getattr(g, "nodes", []):
            b_id = getattr(n.data, "block_id", "").lower().strip()
            if b_id in ("custom", "custom_module"):
                dep_id = getattr(n.data, "custom_module_id", "") or getattr(n.data, "label", "")
                clean_dep = normalize_rel_path(dep_id)
                if clean_dep.endswith(".arch"):
                    clean_dep = clean_dep[:-5]

                # Resolve [modules] alias if present
                if clean_dep in modules_map:
                    alias_target = normalize_rel_path(modules_map[clean_dep])
                    if alias_target.startswith(graphs_prefix):
                        alias_target = alias_target[len(graphs_prefix):]
                    if alias_target.endswith(".arch"):
                        alias_target = alias_target[:-5]
                    clean_dep = alias_target

                if clean_dep and clean_dep not in graphs:
                    candidates = [
                        graphs_root / f"{clean_dep}.arch",
                        graphs_root / "modules" / f"{clean_dep}.arch",
                    ]
                    for candidate in candidates:
                        if candidate.is_file():
                            rel = normalize_rel_path(str(candidate.relative_to(graphs_root)))
                            key = rel[:-5] if rel.endswith(".arch") else rel
                            if key not in graphs:
                                try:
                                    d = json.loads(candidate.read_text(encoding="utf-8"))
                                    nodes = [
                                        Node(id=item["id"], data=NodeData(**item["data"]), position=item.get("position"))
                                        for item in d.get("nodes", [])
                                    ]
                                    edges = [Edge(**e) for e in d.get("edges", [])]
                                    vars_list = [
                                        ArchVariableModel(**v)
                                        for v in (d.get("variables") or d.get("parameters") or [])
                                        if isinstance(v, dict)
                                    ]
                                    graphs[key] = GraphData(
                                        name=d.get("name", key),
                                        nodes=nodes,
                                        edges=edges,
                                        variables=vars_list,
                                    )
                                    file_paths[key] = key
                                    queue.append(key)
                                    break
                                except Exception:
                                    pass


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from graphVFS import router as vfs_router
app.include_router(vfs_router)


@app.get("/api/blocks", response_model=List[BlockDef])
def get_blocks():
    return get_all_block_defs()


@app.get("/api/blocks/{block_id}/docs")
def get_block_docs(block_id: str):
    from blocks import get_block_by_id
    block = get_block_by_id(block_id)
    if not block:
        raise HTTPException(status_code=404, detail="Block not found")
    return block.docs()


# ─── Workspace Filesystem Browser & Native Picker ────────────────────────────

def _list_drives() -> List[str]:
    if hasattr(os, "listdrives"):
        return [d.replace("\\", "/") for d in os.listdrives()]
    if os.name == "nt":
        import string
        return [f"{c}:/" for c in string.ascii_uppercase if os.path.exists(f"{c}:/")]
    return ["/"]


@app.get("/api/fs/default")
def get_default_workspace():
    return {
        "path": str(DEFAULT_WORKSPACE_ROOT).replace("\\", "/"),
        "name": DEFAULT_WORKSPACE_ROOT.name,
    }


@app.get("/api/fs/list")
def list_directories(path: Optional[str] = Query(None, description="Directory path to browse")):
    try:
        if path and path.strip():
            target = resolve_dir(path.strip())
        else:
            target = PROJECT_ROOT

        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail=f"Directory not found: {path}")

        dirs = []
        py_count = 0
        arch_count = 0
        has_toml = (target / "archide.toml").is_file()

        try:
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            raise HTTPException(status_code=403, detail=f"Permission denied: {target}")

        for entry in entries:
            if entry.name.startswith(".") or entry.name in IGNORED_DIRS:
                continue
            if entry.is_dir():
                try:
                    child_has_toml = (entry / "archide.toml").is_file()
                except Exception:
                    child_has_toml = False
                dirs.append({
                    "name": entry.name,
                    "path": str(entry).replace("\\", "/"),
                    "has_toml": child_has_toml,
                })
            elif entry.is_file():
                if entry.name.endswith(".py"):
                    py_count += 1
                elif entry.name.endswith(".arch"):
                    arch_count += 1

        parent = str(target.parent).replace("\\", "/") if target.parent != target else None
        return {
            "current": str(target).replace("\\", "/"),
            "name": target.name or str(target),
            "parent": parent,
            "has_toml": has_toml,
            "py_count": py_count,
            "arch_count": arch_count,
            "dirs": dirs,
            "drives": _list_drives(),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _open_native_folder_dialog(initial_dir: str) -> Optional[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    selected = filedialog.askdirectory(
        initialdir=initial_dir if os.path.isdir(initial_dir) else str(PROJECT_ROOT),
        title="Select ArchIDE Workspace Folder",
    )
    root.destroy()
    return selected.replace("\\", "/") if selected else None


@app.post("/api/fs/pick")
async def pick_workspace_directory(initial_dir: Optional[str] = None):
    start = str(resolve_dir(initial_dir)) if initial_dir else str(storage.workspace_root)
    try:
        selected = await asyncio.to_thread(_open_native_folder_dialog, start)
        if selected:
            return {"picked": True, "path": selected}
        return {"picked": False, "path": None}
    except Exception as e:
        return {"picked": False, "path": None, "error": str(e)}


# ─── Compile / Check / Decompile ─────────────────────────────────────────────

@app.post("/api/compile")
def compile_graph(request: CompileRequest):
    try:
        ws_root, graphs_root, graphs_dir_rel = _resolve_workspace_paths(
            request.workspace_dir or request.output_dir
        )
        graphs = dict(request.graphs)
        file_paths = dict(request.file_paths)
        _load_missing_submodules(graphs, file_paths, graphs_root, graphs_dir_rel, request.modules)

        files, node_shapes, node_params = generate_pytorch_code(
            graphs,
            request.main_graph_id,
            file_paths,
            scope=request.scope,
            active_graph_id=request.active_graph_id,
        )

        # Build combined code for each [[links]] entry in archide.toml
        effective_links = request.links
        if not effective_links:
            cfg = storage.load_config_for_root(ws_root)
            effective_links = [lnk.model_dump() for lnk in cfg.links]

        linked_files = bundle_linked_files(
            files,
            graphs,
            effective_links,
            graphs_dir=graphs_dir_rel,
        )

        # Only write compiled Python files to disk for links with sync == True
        if request.write_to_disk and effective_links:
            write_root = resolve_dir(request.output_dir) if request.output_dir else ws_root
            for lnk in effective_links:
                if not isinstance(lnk, dict) or not lnk.get("sync"):
                    continue
                py_rel = normalize_rel_path(lnk.get("python", ""))
                if py_rel and py_rel in linked_files:
                    out_file = write_root / py_rel
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_file, "w", encoding="utf-8") as f:
                        f.write(linked_files[py_rel])

        serialisable_shapes = {
            node_id: {port: list(shape) for port, shape in ports.items()}
            for node_id, ports in node_shapes.items()
        }

        resp = {
            "files": files,
            "linked_files": linked_files,
            "node_shapes": serialisable_shapes,
            "node_params": node_params,
        }
        print_payloads(request, resp)
        return resp
    except ShapeError as e:
        all_errs = getattr(e, "errors", None) or [e]
        partial_shapes = getattr(e, "node_shapes", None) or {}
        serialisable_partial = {
            node_id: {port: list(shape) for port, shape in ports.items()}
            for node_id, ports in partial_shapes.items()
        }
        raise HTTPException(
            status_code=422,
            detail={
                "error": "ShapeMismatch",
                "message": str(e),
                "node_id": e.node_id,
                "node_label": e.node_label,
                "graph_id": e.graph_id,
                "call_path": e.call_path,
                "edge_ids": e.edge_ids,
                "node_shapes": serialisable_partial,
                "errors": [
                    {
                        "error": "ShapeMismatch",
                        "message": str(err),
                        "node_id": err.node_id,
                        "node_label": err.node_label,
                        "graph_id": err.graph_id,
                        "call_path": err.call_path,
                        "edge_ids": err.edge_ids,
                    }
                    for err in all_errs
                ],
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/check")
def check_shapes(request: CheckRequest):
    """
    Runs the static shape inference pass without generating code.
    Returns per-node output shapes and auto-inferred parameters, collecting all errors.
    """
    try:
        from compiler import shape_inference_multi_graph
        _, graphs_root, graphs_dir_rel = _resolve_workspace_paths(request.workspace_dir)
        graphs = dict(request.graphs)
        file_paths = dict(request.file_paths)
        _load_missing_submodules(graphs, file_paths, graphs_root, graphs_dir_rel, request.modules)

        node_shapes, node_params = shape_inference_multi_graph(
            graphs,
            request.main_graph_id,
            scope=request.scope,
            active_graph_id=request.active_graph_id,
            fail_fast=request.fail_fast,
        )
        serialisable = {
            node_id: {port: list(shape) for port, shape in ports.items()}
            for node_id, ports in node_shapes.items()
        }
        resp = {"ok": True, "node_shapes": serialisable, "node_params": node_params, "errors": []}
        print_payloads(request, resp)
        return resp
    except ShapeError as e:
        all_errs = getattr(e, "errors", None) or [e]
        partial_shapes = getattr(e, "node_shapes", None) or {}
        serialisable_partial = {
            node_id: {port: list(shape) for port, shape in ports.items()}
            for node_id, ports in partial_shapes.items()
        }
        raise HTTPException(
            status_code=422,
            detail={
                "error": "ShapeMismatch",
                "message": str(e),
                "node_id": e.node_id,
                "node_label": e.node_label,
                "graph_id": e.graph_id,
                "call_path": e.call_path,
                "edge_ids": e.edge_ids,
                "node_shapes": serialisable_partial,
                "errors": [
                    {
                        "error": "ShapeMismatch",
                        "message": str(err),
                        "node_id": err.node_id,
                        "node_label": err.node_label,
                        "graph_id": err.graph_id,
                        "call_path": err.call_path,
                        "edge_ids": err.edge_ids,
                    }
                    for err in all_errs
                ],
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _rewrite_module_ids_for_rel_dir(arch_dict: Dict[str, Any], rel_dir: str) -> None:
    """Prefix relative directory onto generated 'modules/...' custom_module_id references."""
    if not rel_dir:
        return
    for n in arch_dict.get("nodes", []):
        data = n.get("data")
        if isinstance(data, dict):
            cid = str(data.get("custom_module_id") or "")
            if cid.startswith("modules/"):
                data["custom_module_id"] = f"{rel_dir}/{cid}"


@app.post("/api/decompile", response_model=DecompileResponse)
def decompile_code(request: DecompileRequest):
    """
    Decompiles PyTorch Python code into ArchIDE Visual Graphs (.arch) and Agentic IR (.ir.json).
    When rel_path is provided, mirrors the relative directory structure under graphs_dir.
    """
    try:
        from python_decompiler import PyTorchASTDecompiler
        from agent_compiler import AgentGraphCompiler

        code_str = request.code.strip()
        if not code_str:
            raise ValueError("Python source code cannot be empty.")

        _, graphs_root, graphs_dir_rel = _resolve_workspace_paths(request.workspace_dir)
        workspace_graphs = str(graphs_root)

        clean_rel = normalize_rel_path(request.rel_path or "")
        if clean_rel:
            rel_dir = posixpath.dirname(clean_rel)
            file_stem = Path(clean_rel).stem
        else:
            rel_dir = ""
            file_stem = request.file_name.replace(".py", "") if request.file_name else "main"

        decompiler = PyTorchASTDecompiler(workspace_dir=workspace_graphs)
        all_irs = decompiler.decompile_all_classes(code_str, file_stem=file_stem)

        if not all_irs:
            raise ValueError("No nn.Module classes found in source code.")

        candidate_root = file_stem.lower()
        if candidate_root not in all_irs:
            candidate_root = list(all_irs.keys())[-1]

        root_graph_key = f"{rel_dir}/{file_stem}" if rel_dir else file_stem
        graphs: Dict[str, Any] = {}

        for cls_stem, ir_data in all_irs.items():
            comp = AgentGraphCompiler(ir_data, workspace_dir=workspace_graphs, all_irs=all_irs)
            arch = comp.compile()
            if rel_dir:
                _rewrite_module_ids_for_rel_dir(arch, rel_dir)

            if cls_stem == candidate_root:
                graph_id = root_graph_key
            else:
                graph_id = f"{rel_dir}/modules/{cls_stem}" if rel_dir else f"modules/{cls_stem}"

            graphs[graph_id] = arch

        primary_arch_path = f"{graphs_dir_rel}/{root_graph_key}.arch"
        subgraph_arch_paths = [
            f"{graphs_dir_rel}/{gid}.arch"
            for gid in graphs
            if gid != root_graph_key
        ]

        node_shapes = None
        node_params = None
        shape_errors: List[Dict[str, Any]] = []
        if request.validate_graph and root_graph_key in graphs:
            try:
                from compiler import shape_inference_multi_graph
                model_graphs: Dict[str, GraphData] = {}
                for gid, g_dict in graphs.items():
                    g_nodes = [
                        Node(id=n["id"], data=NodeData(**n["data"]), position=n.get("position"))
                        for n in g_dict.get("nodes", [])
                    ]
                    g_edges = [Edge(**e) for e in g_dict.get("edges", [])]
                    g_vars = [
                        ArchVariableModel(**v)
                        for v in (g_dict.get("variables") or g_dict.get("parameters") or [])
                        if isinstance(v, dict)
                    ]
                    model_graphs[gid] = GraphData(
                        name=g_dict.get("name", gid),
                        nodes=g_nodes,
                        edges=g_edges,
                        variables=g_vars,
                    )
                ns, np = shape_inference_multi_graph(model_graphs, root_graph_key, scope="all", fail_fast=False)
                node_shapes = {
                    nid: {port: list(shape) for port, shape in ports.items()}
                    for nid, ports in ns.items()
                }
                node_params = np
            except ShapeError as se:
                all_errs = getattr(se, "errors", None) or [se]
                partial = getattr(se, "node_shapes", None) or {}
                node_shapes = {
                    nid: {port: list(shape) for port, shape in ports.items()}
                    for nid, ports in partial.items()
                }
                shape_errors = [
                    {
                        "error": "ShapeMismatch",
                        "message": str(err),
                        "node_id": err.node_id,
                        "node_label": err.node_label,
                        "graph_id": err.graph_id,
                        "call_path": err.call_path,
                        "edge_ids": err.edge_ids,
                    }
                    for err in all_errs
                ]
            except Exception as ve:
                print(f"[Decompile] Shape validation warning: {ve}")

        return DecompileResponse(
            success=True,
            main_graph_id=root_graph_key,
            graphs=graphs,
            all_irs=all_irs,
            node_shapes=node_shapes,
            node_params=node_params,
            shape_errors=shape_errors,
            primary_arch_path=primary_arch_path,
            subgraph_arch_paths=subgraph_arch_paths,
        )
    except Exception as e:
        return DecompileResponse(
            success=False,
            main_graph_id=request.file_name.replace(".py", "") if request.file_name else "main",
            error=str(e),
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)


# ─── State Save / Load ───────────────────────────────────────────────────────

class StateSaveRequest(BaseModel):
    dir: str
    files: Optional[Dict[str, Any]] = None
    graphs: Optional[Dict[str, Any]] = None


@app.post("/api/state/save")
def save_state(request: StateSaveRequest):
    """
    Safely persists ArchIDE-managed files (archide.toml, graphs_dir/*.arch, and sync=True linked .py)
    to the requested directory without touching unrelated repo files or protected scripts.
    """
    try:
        files_to_save: Dict[str, Any] = dict(request.files or {})
        if not files_to_save and request.graphs:
            for k, v in request.graphs.items():
                clean_k = normalize_rel_path(k)
                if clean_k.endswith(".arch"):
                    clean_k = clean_k[:-5]
                files_to_save[f"graphs/{clean_k}.arch"] = v
        out_path = storage.save_vfs_state(dest_dir=request.dir, files=files_to_save)
        return {"ok": True, "path": out_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/state/load")
def load_state(dir: str = Query(..., description="Directory to load state from")):
    """
    Safely loads archide.toml, *.arch, and *.py files from the given directory.
    Returns { ok, root, config, files, graphs, python }.
    """
    try:
        data = storage.load_vfs_state(dir)
        cfg = data.get("config", {})
        graphs_dir = normalize_rel_path(cfg.get("graphs_dir", "graphs")).rstrip("/") or "graphs"
        graphs_prefix = f"{graphs_dir}/"

        graphs: Dict[str, Any] = {}
        python: Dict[str, str] = {}
        for rel_path, content in data.get("files", {}).items():
            if rel_path.endswith(".arch"):
                file_id = rel_path[:-5]
                if file_id.startswith(graphs_prefix):
                    file_id = file_id[len(graphs_prefix):]
                graphs[file_id] = content
            elif rel_path.endswith(".py"):
                python[rel_path] = content

        return {
            "ok": True,
            "root": data.get("root"),
            "config": cfg,
            "files": data.get("files", {}),
            "graphs": graphs,
            "python": python,
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Directory not found or empty: {dir}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
