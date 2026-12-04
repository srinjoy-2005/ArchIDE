from pydantic import BaseModel
from typing import List, Any, Optional, Dict

class Edge(BaseModel):
    id: str
    source: str
    sourceHandle: str
    target: str
    targetHandle: str

class NodeData(BaseModel):
    block_id: str = ""
    label: str = ""
    is_functional: bool = False
    paramValues: dict = {}
    varName: str = ""  # optional user-defined output variable name
    custom_module_id: str = ""
    inputs: List[Any] = []
    outputs: List[Any] = []
    inferredShapes: Dict[str, Any] = {}
    inferredParams: Dict[str, Any] = {}

    model_config = {"extra": "allow"}

class Node(BaseModel):
    id: str
    data: NodeData
    position: Optional[Dict[str, float]] = None

    model_config = {"extra": "allow"}

class ParamDef(BaseModel):
    name: str
    type: str                   # "int", "float", "string", "bool", "shape", "tuple"
    default: Any
    read_only: bool = False     # If True, shown greyed-out in UI (e.g. inferred shapes)
    auto_infer: bool = False    # If True, shown greyed-out in UI (e.g. inferred shapes)
    section: str = "basic"      # "shape" | "basic" | "advanced"
    description: str = ""       # Tooltip text shown in the UI

class ArchVariableModel(BaseModel):
    """Mirrors the frontend ArchVariable type."""
    id: str = ""
    name: str
    type: str = "int"           # "int" | "float" | "bool" | "string"
    default: Any = None
    description: str = ""
    scope: str = "init_param"   # "init_param" | "local_const"

class GraphData(BaseModel):
    name: str = "Model"
    variables: List[ArchVariableModel] = []
    # Legacy alias — still accepted in old payloads, migrated on load
    parameters: List[ParamDef] = []
    nodes: List[Node]
    edges: List[Edge]
    attributes: Dict[str, Any] = {}

class CompileRequest(BaseModel):
    main_graph_id: str
    graphs: Dict[str, GraphData]
    file_paths: Dict[str, str] = {}
    scope: str = "all"  # "all" | "active"
    active_graph_id: Optional[str] = None
    fail_fast: bool = False
    write_to_disk: bool = False
    output_dir: Optional[str] = None
    workspace_dir: Optional[str] = None
    links: List[Dict[str, Any]] = []
    modules: Dict[str, str] = {}

class CheckRequest(BaseModel):
    main_graph_id: str
    graphs: Dict[str, GraphData]
    file_paths: Dict[str, str] = {}
    scope: str = "all"  # "all" | "active"
    active_graph_id: Optional[str] = None
    fail_fast: bool = False
    workspace_dir: Optional[str] = None
    modules: Dict[str, str] = {}

class FolderData(BaseModel):
    id: str
    name: str
    parentId: Optional[str] = None
    isExpanded: bool = True

class ProjectFileData(BaseModel):
    id: str
    name: str
    parentId: Optional[str] = None
    path: Optional[str] = None
    parameters: List[ParamDef] = []
    nodes: List[Node] = []
    edges: List[Edge] = []

class ArchIDEProject(BaseModel):
    name: str = "MyModelProject"
    version: str = "1.0.0"
    entry_point: str = "main"
    folders: List[FolderData] = []
    files: List[ProjectFileData] = []

class PortDef(BaseModel):
    id: str
    name: str
    type: str = "tensor"
    # if true, the frontend lets the user connect multiple edges
    # to this single port 
    is_list: bool = False
    # Suggested Python variable name for this port's output tensor
    var_hint: Optional[str] = None

class BlockDef(BaseModel):
    id: str
    name: str
    category: str
    color: str
    is_functional: bool
    inputs: List[PortDef]
    outputs: List[PortDef]
    params: List[ParamDef]


class DecompileRequest(BaseModel):
    code: str
    file_name: Optional[str] = "main"
    validate_graph: bool = True
    rel_path: Optional[str] = None
    workspace_dir: Optional[str] = None


class DecompileResponse(BaseModel):
    success: bool
    main_graph_id: str = "main"
    graphs: Dict[str, Any] = {}
    all_irs: Dict[str, Any] = {}
    error: Optional[str] = None
    node_shapes: Optional[Dict[str, Any]] = None
    node_params: Optional[Dict[str, Any]] = None
    shape_errors: List[Dict[str, Any]] = []
    primary_arch_path: Optional[str] = None
    subgraph_arch_paths: List[str] = []

