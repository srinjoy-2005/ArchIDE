from fastapi import HTTPException, FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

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
from compiler import topological_sort, generate_pytorch_code, shape_inference_pass, ShapeError
from storage import storage
import json
import os

def print_payloads(req_model, resp_dict):
    print("\n\033[96m--- INCOMING PAYLOAD ---")
    print(json.dumps(req_model.model_dump(), indent=2))
    print("------------------------\033[0m\n")
    print("\n\033[92m--- OUTGOING PAYLOAD ---")
    print(json.dumps(resp_dict, indent=2))
    print("------------------------\033[0m\n")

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

@app.post("/api/compile")
def compile_graph(request: CompileRequest):
    try:
        # Load missing submodules from workspace/graphs ONLY IF explicitly referenced by a node
        graphs = dict(request.graphs)
        file_paths = dict(request.file_paths)
        graphs_dir = os.path.join(os.path.dirname(__file__), '../workspace/graphs')
        if os.path.exists(graphs_dir):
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
                        clean_dep = dep_id.replace(".arch", "").strip("/")
                        if clean_dep and clean_dep not in graphs:
                            candidates = [
                                os.path.join(graphs_dir, f"{clean_dep}.arch"),
                                os.path.join(graphs_dir, f"modules/{clean_dep}.arch"),
                            ]
                            for candidate in candidates:
                                if os.path.isfile(candidate):
                                    rel = os.path.relpath(candidate, graphs_dir)
                                    key = rel[:-5].replace("\\", "/")
                                    if key not in graphs:
                                        try:
                                            with open(candidate, "r", encoding="utf-8") as fp:
                                                d = json.load(fp)
                                            nodes = [Node(id=item["id"], data=NodeData(**item["data"]), position=item.get("position")) for item in d.get("nodes", [])]
                                            edges = [Edge(**e) for e in d.get("edges", [])]
                                            vars = [ArchVariableModel(**v) for v in (d.get("variables") or d.get("parameters") or []) if isinstance(v, dict)]
                                            graphs[key] = GraphData(name=d.get("name", key), nodes=nodes, edges=edges, variables=vars)
                                            file_paths[key] = key
                                            queue.append(key)
                                            break
                                        except Exception:
                                            pass

        files, node_shapes, node_params = generate_pytorch_code(
            graphs,
            request.main_graph_id,
            file_paths,
            scope=request.scope,
            active_graph_id=request.active_graph_id,
        )
        
        # Only write compiled Python files to disk when explicitly requested by the session
        if request.write_to_disk:
            from storage import resolve_dir
            if request.output_dir:
                python_dir = str(resolve_dir(request.output_dir) / "python")
            else:
                python_dir = os.path.join(os.path.dirname(__file__), '../workspace/python')
            os.makedirs(python_dir, exist_ok=True)

            for path_key, code_content in files.items():
                out_file = os.path.join(python_dir, f"{path_key}.py")
                os.makedirs(os.path.dirname(out_file), exist_ok=True)
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(code_content)
                
        # Convert tuples to lists for JSON serialisation
        serialisable_shapes = {
            node_id: {port: list(shape) for port, shape in ports.items()}
            for node_id, ports in node_shapes.items()
        }
                
        resp = {"files": files, "node_shapes": serialisable_shapes, "node_params": node_params}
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
        node_shapes, node_params = shape_inference_multi_graph(
            request.graphs,
            request.main_graph_id,
            scope=request.scope,
            active_graph_id=request.active_graph_id,
            fail_fast=request.fail_fast,
        )
        # Convert tuples to lists for JSON serialisation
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


@app.post("/api/decompile", response_model=DecompileResponse)
def decompile_code(request: DecompileRequest):
    """
    Decompiles PyTorch Python code into ArchIDE Visual Graphs (.arch) and Agentic IR (.ir.json).
    Supports multi-class architectures, custom submodules, shape validation, and topological auto-layout.
    """
    try:
        from python_decompiler import PyTorchASTDecompiler
        from agent_compiler import AgentGraphCompiler

        code_str = request.code.strip()
        if not code_str:
            raise ValueError("Python source code cannot be empty.")

        file_stem = request.file_name.replace(".py", "") if request.file_name else "main"
        workspace_graphs = os.path.abspath(os.path.join(os.path.dirname(__file__), "../workspace/graphs"))

        decompiler = PyTorchASTDecompiler(workspace_dir=workspace_graphs)
        all_irs = decompiler.decompile_all_classes(code_str, file_stem=file_stem)

        if not all_irs:
            raise ValueError("No nn.Module classes found in source code.")

        # Determine the root class from the decompiler
        # If file_stem.lower() is in all_irs, use that; otherwise pick the last topologically sorted class
        candidate_root = file_stem.lower()
        if candidate_root not in all_irs:
            candidate_root = list(all_irs.keys())[-1]

        graphs: Dict[str, Any] = {}
        for cls_stem, ir_data in all_irs.items():
            comp = AgentGraphCompiler(ir_data, workspace_dir=workspace_graphs, all_irs=all_irs)
            arch = comp.compile()

            # Map graph IDs: root class is file_stem (e.g. "main"), submodules are "modules/{cls_stem}"
            if cls_stem == candidate_root:
                graph_id = file_stem
            else:
                graph_id = f"modules/{cls_stem}"

            graphs[graph_id] = arch

        # Run multi-graph shape validation pass if requested (non-blocking: returns shapes & structured warnings)
        node_shapes = None
        node_params = None
        shape_errors: List[Dict[str, Any]] = []
        if request.validate_graph and file_stem in graphs:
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
                ns, np = shape_inference_multi_graph(model_graphs, file_stem, scope="all", fail_fast=False)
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
            main_graph_id=file_stem,
            graphs=graphs,
            all_irs=all_irs,
            node_shapes=node_shapes,
            node_params=node_params,
            shape_errors=shape_errors,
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
    dir: str  # Destination directory path
    files: Optional[Dict[str, Any]] = None  # Full VFS files map: { rel_path: content }
    graphs: Optional[Dict[str, Any]] = None  # Fallback for legacy calls
    python: Optional[Dict[str, str]] = None  # Fallback for legacy calls
    python_dir: Optional[str] = None  # Optional override for the python/ source dir


@app.post("/api/state/save")
def save_state(request: StateSaveRequest):
    """
    Mirrors the browser VFS state to the requested directory, pruning redundant files.
    """
    try:
        if request.files is not None:
            out_path = storage.mirror_vfs_state(dest_dir=request.dir, files=request.files)
        else:
            out_path = storage.save_state_bundle(
                dest_dir=request.dir,
                graphs=request.graphs,
                python=request.python,
                python_dir=request.python_dir,
            )
        return {"ok": True, "path": out_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/state/load")
def load_state(dir: str = Query(..., description="Directory to load state from")):
    """
    Reads all files from the given directory and returns:
    { ok: True, files: { [rel_path]: content }, graphs: {...}, python: {...} }
    """
    try:
        data = storage.load_vfs_state(dir)
        # Also populate graphs and python keys for backwards compatibility
        graphs: Dict[str, Any] = {}
        python: Dict[str, str] = {}
        for rel_path, content in data.get("files", {}).items():
            if rel_path.endswith(".arch"):
                # Clean file_id relative to graphs/
                file_id = rel_path[:-5]
                if file_id.startswith("graphs/"):
                    file_id = file_id[7:]
                graphs[file_id] = content
            elif rel_path.endswith(".py"):
                python_rel = rel_path[7:] if rel_path.startswith("python/") else rel_path
                python[python_rel] = content

        return {"ok": True, "files": data.get("files", {}), "graphs": graphs, "python": python}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Directory not found or empty: {dir}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
