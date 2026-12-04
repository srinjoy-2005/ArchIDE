import pytest
import httpx
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main import app

@pytest.fixture
def anyio_backend():
    return 'asyncio'

def wrap_payload(nodes, edges):
    return {
        "main_graph_id": "main",
        "graphs": {
            "main": {
                "name": "Main",
                "nodes": nodes,
                "edges": edges
            }
        }
    }

@pytest.mark.anyio
async def test_compile_shape_mismatch():
    nodes = [
        {"id": "node_input_a", "data": {"block_id": "input", "label": "Input A", "paramValues": {"shape": "(4, 3)"}}},
        {"id": "node_input_b", "data": {"block_id": "input", "label": "Input B", "paramValues": {"shape": "(3, 4)"}}},
        {"id": "node_mul", "data": {"block_id": "mul", "label": "Multiply", "paramValues": {}}}
    ]
    edges = [
        {"id": "edge_a", "source": "node_input_a", "sourceHandle": "out", "target": "node_mul", "targetHandle": "in"},
        {"id": "edge_b", "source": "node_input_b", "sourceHandle": "out", "target": "node_mul", "targetHandle": "in"}
    ]
    payload = wrap_payload(nodes, edges)
    
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/check", json=payload)
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data
        assert "not broadcastable" in data["detail"].get("message", "")
        assert data["detail"].get("node_id") == "node_mul"

@pytest.mark.anyio
async def test_get_blocks():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/blocks")
        assert response.status_code == 200
        blocks = response.json()
        assert isinstance(blocks, list)
        assert len(blocks) > 0
        assert any(b["id"] == "linear" for b in blocks)

@pytest.mark.anyio
async def test_compile_cycle():
    nodes = [
        {"id": "n1", "data": {"block_id": "linear", "label": "A", "paramValues": {}}},
        {"id": "n2", "data": {"block_id": "linear", "label": "B", "paramValues": {}}}
    ]
    edges = [
        {"id": "e1", "source": "n1", "sourceHandle": "out", "target": "n2", "targetHandle": "in"},
        {"id": "e2", "source": "n2", "sourceHandle": "out", "target": "n1", "targetHandle": "in"}
    ]
    payload = wrap_payload(nodes, edges)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/compile", json=payload)
        assert response.status_code == 400
        assert "Cycle detected" in response.json().get("detail", "")

@pytest.mark.anyio
async def test_compile_success():
    nodes = [
        {"id": "n1", "data": {"block_id": "input", "label": "Input", "paramValues": {"shape": "(2, 10)"}}},
        {"id": "n2", "data": {"block_id": "linear", "label": "Linear", "paramValues": {"in_features": 10, "out_features": 5}}},
        {"id": "n3", "data": {"block_id": "output", "label": "Output", "paramValues": {}}}
    ]
    edges = [
        {"id": "e1", "source": "n1", "sourceHandle": "out", "target": "n2", "targetHandle": "in"},
        {"id": "e2", "source": "n2", "sourceHandle": "out", "target": "n3", "targetHandle": "in"}
    ]
    payload = wrap_payload(nodes, edges)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/compile", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "files" in data
        assert "nn.Linear" in data["files"]["main"]
        # Issue #30: Ensure unreferenced modules in workspace/graphs are NOT compiled or included
        assert set(data["files"].keys()) == {"main"}

@pytest.mark.anyio
async def test_save_and_load_state(tmp_path):
    target_dir = str(tmp_path / "saved_state")
    sample_files = {
        "archide.toml": (
            '[project]\nname = "saved_state"\nentry_graph = "graphs/main.arch"\n\n'
            '[directories]\ngraphs_dir = "graphs"\n\n'
            '[[links]]\nid = "link_main"\npython = "main.py"\narch = "graphs/main.arch"\nsubgraphs = []\nsync = true\n'
        ),
        "graphs/main.arch": {"name": "main", "nodes": [{"id": "n1"}], "edges": []},
        "graphs/sub/block.arch": {"name": "block", "nodes": [], "edges": []},
        "main.py": "import torch\nprint('hello')",
        "sub/block.py": "import torch\nclass Block: pass",
    }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # Save state
        save_res = await client.post("/api/state/save", json={
            "dir": target_dir,
            "files": sample_files
        })
        assert save_res.status_code == 200
        assert save_res.json()["ok"] is True

        # Verify archide.toml, graphs, and sync=true linked .py written; unlinked sub/block.py untouched
        assert (tmp_path / "saved_state" / "archide.toml").exists()
        assert (tmp_path / "saved_state" / "graphs" / "main.arch").exists()
        assert (tmp_path / "saved_state" / "graphs" / "sub" / "block.arch").exists()
        assert (tmp_path / "saved_state" / "main.py").exists()
        assert not (tmp_path / "saved_state" / "sub" / "block.py").exists()

        # Load state
        load_res = await client.get(f"/api/state/load?dir={target_dir}")
        assert load_res.status_code == 200
        loaded_data = load_res.json()
        assert loaded_data["ok"] is True
        assert "main" in loaded_data["graphs"]
        assert "sub/block" in loaded_data["graphs"]
        assert "main.py" in loaded_data["python"]
        assert "print('hello')" in loaded_data["python"]["main.py"]

@pytest.mark.anyio
async def test_mirror_vfs_state_and_prune(tmp_path):
    target_dir = tmp_path / "mirrored_workspace"
    target_dir.mkdir(parents=True, exist_ok=True)
    # Pre-existing unrelated repo files and protected (sync=false) script must NEVER be deleted or overwritten
    (target_dir / "README.md").write_text("# Untouched Repo", encoding="utf-8")
    (target_dir / "protected.py").write_text("# Original user code", encoding="utf-8")

    initial_vfs = {
        "archide.toml": (
            '[project]\nname = "mirrored"\nentry_graph = "graphs/main.arch"\n\n'
            '[directories]\ngraphs_dir = "graphs"\n\n'
            '[[links]]\nid = "l1"\npython = "protected.py"\narch = "graphs/main.arch"\nsubgraphs = []\nsync = false\n'
        ),
        "graphs/main.arch": {"name": "main", "nodes": [{"id": "n1"}], "edges": []},
        "graphs/sub.arch": {"name": "sub", "nodes": [{"id": "n2"}], "edges": []},
        "protected.py": "# Modified in-memory should NOT overwrite disk when sync=false",
    }

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1. Initial save
        res1 = await client.post("/api/state/save", json={
            "dir": str(target_dir),
            "files": initial_vfs
        })
        assert res1.status_code == 200
        assert (target_dir / "archide.toml").exists()
        assert (target_dir / "graphs" / "main.arch").exists()
        assert (target_dir / "graphs" / "sub.arch").exists()
        assert (target_dir / "README.md").read_text(encoding="utf-8") == "# Untouched Repo"
        assert (target_dir / "protected.py").read_text(encoding="utf-8") == "# Original user code"

        # 2. Second save: user deleted "graphs/sub.arch" in browser
        updated_vfs = {
            "archide.toml": initial_vfs["archide.toml"],
            "graphs/main.arch": {"name": "main", "nodes": [{"id": "n1"}], "edges": []},
            "protected.py": "# Original user code",
        }
        res2 = await client.post("/api/state/save", json={
            "dir": str(target_dir),
            "files": updated_vfs
        })
        assert res2.status_code == 200

        # Deleted graph inside graphs/ IS pruned, while repo files & protected.py stay intact
        assert (target_dir / "graphs" / "main.arch").exists()
        assert not (target_dir / "graphs" / "sub.arch").exists()
        assert (target_dir / "README.md").exists()
        assert (target_dir / "protected.py").read_text(encoding="utf-8") == "# Original user code"

        # 3. Load state: verify README.md is skipped and only graphs + .py + archide.toml load
        load_res = await client.get(f"/api/state/load?dir={target_dir}")
        assert load_res.status_code == 200
        loaded = load_res.json()
        assert "files" in loaded
        assert "archide.toml" in loaded["files"]
        assert "graphs/main.arch" in loaded["files"]
        assert "graphs/sub.arch" not in loaded["files"]
        assert "protected.py" in loaded["files"]
        assert "README.md" not in loaded["files"]


@pytest.mark.anyio
async def test_api_decompile_single_class():
    code = """
import torch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, in_features: int = 64, out_features: int = 10):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.fc(x)
"""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/decompile", json={"code": code, "file_name": "main.py"})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert "main" in data["graphs"]
        graph = data["graphs"]["main"]
        assert len(graph["nodes"]) >= 3  # in, fc, out
        assert len(graph["edges"]) >= 2


@pytest.mark.anyio
async def test_api_decompile_multi_class():
    code = """
import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3)
    def forward(self, x):
        return self.conv(x)

class TopNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = Block()
    def forward(self, x):
        return self.b(x)
"""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/decompile", json={"code": code, "file_name": "main"})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert "main" in data["graphs"]
        assert "modules/block" in data["graphs"]
        # TopNet should inherit Conv2d input shape (1, 3, 224, 224) from Block and validate cleanly
        assert data["shape_errors"] == []


@pytest.mark.anyio
async def test_linear_string_int_coercion():
    """Regression: Linear(in_features='64') receiving (2, 64) must not raise 'expected 64, got 64'."""
    nodes = [
        {"id": "n1", "data": {"block_id": "input", "label": "Input", "paramValues": {"shape": "(2, 64)"}}},
        {"id": "n2", "data": {"block_id": "linear", "label": "FC1", "paramValues": {"in_features": "64", "out_features": "64"}}},
        {"id": "n3", "data": {"block_id": "linear", "label": "FC2", "paramValues": {"in_features": 64, "out_features": 10}}},
        {"id": "n4", "data": {"block_id": "output", "label": "Output", "paramValues": {}}},
    ]
    edges = [
        {"id": "e1", "source": "n1", "sourceHandle": "out", "target": "n2", "targetHandle": "in"},
        {"id": "e2", "source": "n2", "sourceHandle": "out", "target": "n3", "targetHandle": "in"},
        {"id": "e3", "source": "n3", "sourceHandle": "out", "target": "n4", "targetHandle": "in"},
    ]
    payload = wrap_payload(nodes, edges)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/check", json=payload)
        assert res.status_code == 200
        shapes = res.json()["node_shapes"]
        assert shapes["n2"]["out"] == [2, 64]
        assert shapes["n3"]["out"] == [2, 10]


@pytest.mark.anyio
async def test_compile_does_not_write_disk_by_default(tmp_path):
    """Compile must not write to disk unless write_to_disk=True and link has sync=True."""
    nodes = [
        {"id": "n1", "data": {"block_id": "input", "label": "Input", "paramValues": {"shape": "(2, 10)"}}},
        {"id": "n2", "data": {"block_id": "linear", "label": "Linear", "paramValues": {"in_features": 10, "out_features": 5}}},
        {"id": "n3", "data": {"block_id": "output", "label": "Output", "paramValues": {}}},
    ]
    edges = [
        {"id": "e1", "source": "n1", "sourceHandle": "out", "target": "n2", "targetHandle": "in"},
        {"id": "e2", "source": "n2", "sourceHandle": "out", "target": "n3", "targetHandle": "in"},
    ]
    out_dir = tmp_path / "session_out"
    synced_link = [{"id": "l1", "python": "main.py", "arch": "graphs/main.arch", "subgraphs": [], "sync": True}]
    payload = {
        **wrap_payload(nodes, edges),
        "write_to_disk": False,
        "output_dir": str(out_dir),
        "links": synced_link,
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/compile", json=payload)
        assert res.status_code == 200
        assert not (out_dir / "main.py").exists()

        # Now explicitly enable write_to_disk=True
        payload_write = {
            **wrap_payload(nodes, edges),
            "write_to_disk": True,
            "output_dir": str(out_dir),
            "links": synced_link,
        }
        res2 = await client.post("/api/compile", json=payload_write)
        assert res2.status_code == 200
        assert (out_dir / "main.py").exists()


@pytest.mark.anyio
async def test_api_decompile_difficult_multiclass_hybrid():
    """Complex multi-class hybrid (ConvStem + ResidualMLP with passthrough Dropout/GELU + TopHybridNet)."""
    code = """
import torch
import torch.nn as nn

class ResidualMLP(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.drop = nn.Dropout(0.1)
        self.fc1 = nn.Linear(dim, 128)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(128, dim)

    def forward(self, x):
        h = self.drop(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.fc2(h)
        return x + h

class ConvStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return self.relu(x)

class TopHybridNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvStem()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten(1)
        self.proj = nn.Linear(32, 64)
        self.mlp = ResidualMLP(dim=64)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
        x = self.flat(x)
        x = self.proj(x)
        x = self.mlp(x)
        return self.head(x)
"""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/decompile", json={"code": code, "file_name": "main.py", "validate_graph": True})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert "main" in data["graphs"]
        assert "modules/convstem" in data["graphs"]
        assert "modules/residualmlp" in data["graphs"]
        # Validate cleanly with zero shape errors and concrete final output shape [1, 10]
        assert data["shape_errors"] == []
        assert data["node_shapes"] is not None
        assert data["node_shapes"]["out"]["in"] == [[1, 10]]


@pytest.mark.anyio
async def test_api_decompile_surfaces_shape_errors_without_blocking():
    """Broken PyTorch code still decompiles into a graph AND returns structured shape_errors + partial shapes."""
    code = """
import torch
import torch.nn as nn

class BrokenNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(99, 10)

    def forward(self, x):
        x = self.fc1(x)
        return self.fc2(x)
"""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/decompile", json={"code": code, "file_name": "main.py", "validate_graph": True})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert "main" in data["graphs"]
        assert len(data["shape_errors"]) == 1
        assert "expected in_features=99" in data["shape_errors"][0]["message"]
        assert data["node_shapes"] is not None


@pytest.mark.anyio
async def test_api_decompile_residual_block_shortcut_first_no_default_args():
    """Regression: ResidualBlock calling opaque self.shortcut(x) before self.conv1(x) with no-default int args."""
    code = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + identity)

class Model(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64, num_classes))

    def forward(self, x_input: torch.Tensor) -> torch.Tensor:
        x = self.stem(x_input)
        x = self.stage1(x)
        x = self.pool(x)
        return self.classifier(x)
"""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.post("/api/decompile", json={"code": code, "file_name": "main.py", "validate_graph": True})
        assert res.status_code == 200
        data = res.json()
        assert data["success"] is True
        assert data["shape_errors"] == []
        rb = data["graphs"]["modules/residualblock"]
        rb_in = next(n for n in rb["nodes"] if n["id"] == "in")
        assert rb_in["data"]["paramValues"]["shape"] == "(1, 64, 224, 224)"





