"""Issue #26: comprehensive tests for hierarchical drill-down, submodule
shape propagation, collect-all error reporting, active file scoping, and compile blocking."""
import json
import os
import sys

import httpx
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from main import app

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../workspace_test/graphs'))


@pytest.fixture
def anyio_backend():
    return 'asyncio'


def load(path):
    with open(os.path.join(WS, path)) as f:
        return json.load(f)


def _mk(i, b, label, pv=None, cm='', ins=('in',), outs=('out',)):
    return {
        'id': i,
        'data': {
            'block_id': b,
            'label': label,
            'paramValues': pv or {},
            'custom_module_id': cm,
            'inputs': [{'id': k, 'name': k, 'type': 'tensor'} for k in ins],
            'outputs': [{'id': k, 'name': k, 'type': 'tensor'} for k in outs],
            'params': [],
        },
    }


def _edge(i, s, t, sh='out', th='in'):
    return {'id': i, 'source': s, 'sourceHandle': sh, 'target': t, 'targetHandle': th}


async def post_check(graphs, main_id, scope="all", active_graph_id=None, fail_fast=False):
    payload = {
        "main_graph_id": main_id,
        "graphs": graphs,
        "scope": scope,
        "active_graph_id": active_graph_id,
        "fail_fast": fail_fast,
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        return await c.post("/api/check", json=payload)


async def post_compile(graphs, main_id, scope="all", active_graph_id=None):
    payload = {
        "main_graph_id": main_id,
        "graphs": graphs,
        "scope": scope,
        "active_graph_id": active_graph_id,
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        return await c.post("/api/compile", json=payload)


@pytest.mark.anyio
async def test_check_all_fails_inside_submodule():
    """Verify that an error inside a submodule reports graph_id and call_path."""
    graphs = {"main": load("main.arch"), "modules/badblock": load("modules/badblock.arch")}
    r = await post_check(graphs, "main")
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["node_id"] == "mul"
    assert d.get("graph_id") == "modules/badblock"
    assert d.get("call_path") == [{"graph_id": "main", "node_id": "sub"}]
    assert "errors" in d
    assert len(d["errors"]) >= 1
    assert d["errors"][0]["node_id"] == "mul"


@pytest.mark.anyio
async def test_check_active_submodule_only_fails():
    """Verify checking a submodule active file evaluates standalone with its own defaults."""
    r = await post_check({"modules/badblock": load("modules/badblock.arch")}, "modules/badblock")
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["node_id"] == "mul"
    assert d.get("graph_id") == "modules/badblock"


@pytest.mark.anyio
async def test_deep_chain_error_in_middle_module():
    """A -> B -> C: C is fine; B misuses C's output; A uses B fine."""
    C = {'name': 'C', 'nodes': [_mk('ci', 'input', 'in', {'shape': '(2, 8)'}, ins=()), _mk('co', 'output', 'out', outs=())],
         'edges': [_edge('ce', 'ci', 'co')]}
    B = {'name': 'B', 'nodes': [_mk('bi', 'input', 'in', {'shape': '(2, 8)'}, ins=()), _mk('bc', 'custom_module', 'C', cm='modules/c'),
                                _mk('bx', 'input', 'x', {'shape': '(5, 3)'}, ins=()), _mk('badd', 'mul', 'BadUse'),
                                _mk('bo', 'output', 'out', outs=())],
         'edges': [_edge('b1', 'bi', 'bc'), _edge('b2', 'bi', 'badd'), _edge('b3', 'bx', 'badd'), _edge('b4', 'badd', 'bo')]}
    A = {'name': 'A', 'nodes': [_mk('ai', 'input', 'in', {'shape': '(2, 8)'}, ins=()), _mk('ab', 'custom_module', 'B', cm='modules/b'),
                                _mk('ao', 'output', 'out', outs=())],
         'edges': [_edge('a1', 'ai', 'ab'), _edge('a2', 'ab', 'ao')]}
    r = await post_check({'main': A, 'modules/b': B, 'modules/c': C}, 'main')
    assert r.status_code == 422
    d = r.json()['detail']
    assert d['graph_id'] == 'modules/b' and d['node_id'] == 'badd'
    assert d['call_path'] == [{'graph_id': 'main', 'node_id': 'ab'}]


@pytest.mark.anyio
async def test_submodule_output_shape_propagation_to_parent():
    """Verify WP1: submodule output tensor shape is concrete in parent graph, not ANY."""
    C = {'name': 'C', 'nodes': [
        _mk('ci', 'input', 'in', {'shape': '(2, 8)'}, ins=()),
        _mk('cl', 'linear', 'l', {'in_features': 8, 'out_features': 4}),
        _mk('co', 'output', 'out', outs=())
    ], 'edges': [_edge('c1', 'ci', 'cl'), _edge('c2', 'cl', 'co')]}

    A = {'name': 'A', 'nodes': [
        _mk('ai', 'input', 'in', {'shape': '(2, 8)'}, ins=()),
        _mk('ab', 'custom_module', 'C', cm='modules/c'),
        _mk('ao', 'output', 'out', outs=())
    ], 'edges': [_edge('a1', 'ai', 'ab'), _edge('a2', 'ab', 'ao')]}

    r = await post_check({'main': A, 'modules/c': C}, 'main')
    assert r.status_code == 200
    shapes = r.json()['node_shapes']
    # Parent output node receives the shape (2, 4) from the submodule C
    assert shapes['ao']['in'] == [[2, 4]]


@pytest.mark.anyio
async def test_collect_all_multiple_independent_errors():
    """Verify WP2: two independent bad branches in the same graph both get collected."""
    G = {'name': 'MultiBad', 'nodes': [
        _mk('in1_a', 'input', 'In1A', {'shape': '(2, 3)'}, ins=()),
        _mk('in1_b', 'input', 'In1B', {'shape': '(5, 7)'}, ins=()),
        _mk('bad_mul_1', 'mul', 'BadMul1'),
        _mk('in2_a', 'input', 'In2A', {'shape': '(10, 4)'}, ins=()),
        _mk('in2_b', 'input', 'In2B', {'shape': '(8, 6)'}, ins=()),
        _mk('bad_mul_2', 'mul', 'BadMul2'),
        _mk('out', 'output', 'Out', outs=()),
    ], 'edges': [
        _edge('e1', 'in1_a', 'bad_mul_1'),
        _edge('e2', 'in1_b', 'bad_mul_1'),
        _edge('e3', 'in2_a', 'bad_mul_2'),
        _edge('e4', 'in2_b', 'bad_mul_2'),
    ]}
    r = await post_check({'main': G}, 'main', fail_fast=False)
    assert r.status_code == 422
    d = r.json()['detail']
    assert 'errors' in d
    err_nodes = {e['node_id'] for e in d['errors']}
    assert 'bad_mul_1' in err_nodes
    assert 'bad_mul_2' in err_nodes


@pytest.mark.anyio
async def test_active_file_check_ignores_unrelated_broken_modules():
    """Verify WP3: active check only verifies the target graph and its dependencies."""
    clean = {'name': 'Clean', 'nodes': [
        _mk('in', 'input', 'In', {'shape': '(2, 4)'}, ins=()),
        _mk('out', 'output', 'Out', outs=())
    ], 'edges': [_edge('e1', 'in', 'out')]}

    broken = {'name': 'Broken', 'nodes': [
        _mk('a', 'input', 'A', {'shape': '(2, 3)'}, ins=()),
        _mk('b', 'input', 'B', {'shape': '(5, 5)'}, ins=()),
        _mk('mul', 'mul', 'BadMul'),
        _mk('out', 'output', 'Out', outs=()),
    ], 'edges': [_edge('e1', 'a', 'mul'), _edge('e2', 'b', 'mul')]}

    graphs = {'modules/clean': clean, 'modules/broken': broken}
    # Checking clean active file succeeds even though modules/broken is malformed
    r = await post_check(graphs, 'modules/clean', scope='active', active_graph_id='modules/clean')
    assert r.status_code == 200
    assert r.json()['ok'] is True


@pytest.mark.anyio
async def test_active_file_compile_blocks_on_broken_dependency():
    """Verify WP3: compiling an active file fails cleanly if its submodule dependency has an error."""
    broken_sub = {'name': 'BrokenSub', 'nodes': [
        _mk('a', 'input', 'A', {'shape': '(2, 3)'}, ins=()),
        _mk('b', 'input', 'B', {'shape': '(5, 5)'}, ins=()),
        _mk('mul', 'mul', 'BadMul'),
        _mk('out', 'output', 'Out', outs=()),
    ], 'edges': [_edge('e1', 'a', 'mul'), _edge('e2', 'b', 'mul')]}

    parent = {'name': 'Parent', 'nodes': [
        _mk('in', 'input', 'In', {'shape': '(2, 3)'}, ins=()),
        _mk('sub', 'custom_module', 'BrokenSub', cm='modules/brokensub'),
        _mk('out', 'output', 'Out', outs=()),
    ], 'edges': [_edge('e1', 'in', 'sub'), _edge('e2', 'sub', 'out')]}

    graphs = {'main': parent, 'modules/brokensub': broken_sub}
    r = await post_compile(graphs, 'main', scope='active', active_graph_id='main')
    assert r.status_code == 422
    d = r.json()['detail']
    assert d['node_id'] == 'mul'
    assert d['graph_id'] == 'modules/brokensub'


@pytest.mark.anyio
async def test_error_response_includes_partial_shapes_and_any_fallback():
    """Issue #9: 422 error detail includes partial node_shapes with concrete upstream shapes and ANY fallback on poisoned nodes."""
    G = {'name': 'PartialShapes', 'nodes': [
        _mk('in1', 'input', 'In1', {'shape': '(2, 8)'}, ins=()),
        _mk('fc1', 'linear', 'FC1', {'in_features': 8, 'out_features': 4}),
        _mk('fc2_bad', 'linear', 'FC2Bad', {'in_features': 16, 'out_features': 2}),
        _mk('relu_after', 'relu', 'ReLUAfter'),
        _mk('out', 'output', 'Out', outs=()),
    ], 'edges': [
        _edge('e1', 'in1', 'fc1'),
        _edge('e2', 'fc1', 'fc2_bad'),
        _edge('e3', 'fc2_bad', 'relu_after'),
        _edge('e4', 'relu_after', 'out'),
    ]}
    r = await post_check({'main': G}, 'main', fail_fast=False)
    assert r.status_code == 422
    d = r.json()['detail']
    assert d['node_id'] == 'fc2_bad'
    assert 'node_shapes' in d
    ns = d['node_shapes']
    # Valid upstream nodes retain their concrete inferred shapes
    assert ns['in1']['out'] == [2, 8]
    assert ns['fc1']['in'] == [2, 8]
    assert ns['fc1']['out'] == [2, 4]
    # Failing node retains its incoming shape and falls back to ANY on output
    assert ns['fc2_bad']['in'] == [2, 4]
    assert ns['fc2_bad']['out'] == ['ANY']
    # Poisoned downstream node receives ANY
    assert ns['relu_after']['in'] == ['ANY']
    assert ns['relu_after']['out'] == ['ANY']

