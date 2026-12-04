"use client";

/**
 * src/components/Header.tsx
 *
 * The top application header bar. Contains:
 * - Brand logo and version badge
 * - Active workspace path indicator + "Load" directory picker modal
 * - "Check Shapes" button (/api/check)
 * - "Reset" button
 * - "Compile" button (/api/compile — previews unlinked/protected graphs, updates sync=true links)
 * - "Save" button (/api/state/save — safely writes archide.toml, graphs_dir/*.arch, sync=true .py)
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import { useReactFlow, useNodes, useEdges } from '@xyflow/react';
import { useEditorStore, useVFSStore } from '../lib/store';
import { Layers, Play, RotateCcw, Bug, Save, FolderOpen, FileCode2 } from 'lucide-react';
import { API_BASE } from '../lib/constants';
import { resolveFilePath, getVFSFilePath } from '../lib/utils';
import { WorkspaceModal } from './WorkspaceModal';

export function Header() {
  const { getNodes, getEdges, setNodes, setEdges } = useReactFlow();
  const nodes = useNodes();
  const edges = useEdges();
  const setGeneratedCode = useEditorStore((s) => s.setGeneratedCode);
  const setShapeErrorNodeId = useEditorStore((s) => s.setShapeErrorNodeId);
  const setNodeErrors = useEditorStore((s) => s.setNodeErrors);
  const setNodeShapes = useEditorStore((s) => s.setNodeShapes);

  const folders = useVFSStore((s) => s.folders);
  const handleCompiledFiles = useVFSStore((s) => s.handleCompiledFiles);
  const files = useVFSStore((s) => s.files);
  const activeFileId = useVFSStore((s) => s.activeFileId);
  const entryFileId = useVFSStore((s) => s.entryFileId);
  const isSaving = useVFSStore((s) => s.isSaving);
  const setIsSaving = useVFSStore((s) => s.setIsSaving);
  const restoreVFSFromFiles = useVFSStore((s) => s.restoreVFSFromFiles);
  const graphsFolderId = useVFSStore((s) => s.graphsFolderId);
  const workspacePath = useVFSStore((s) => s.workspacePath);
  const config = useVFSStore((s) => s.config);
  const lastCompiledFileId = useVFSStore((s) => s.lastCompiledFileId);
  const switchFile = useVFSStore((s) => s.switchFile);

  const [compiling, setCompiling] = useState(false);
  const [checkStatus, setCheckStatus] = useState<'idle' | 'checking' | 'ok' | 'error'>('idle');
  const [checkMsg, setCheckMsg] = useState('');
  const [saveStatus, setSaveStatus] = useState<'idle' | 'saving' | 'ok' | 'error'>('idle');
  const [loadStatus, setLoadStatus] = useState<'idle' | 'loading' | 'ok' | 'error'>('idle');
  const [pickerOpen, setPickerOpen] = useState(false);

  const didInitialLoadRef = useRef(false);

  /** Load workspace directory from backend and hydrate browser VFS */
  const loadWorkspaceDir = useCallback(
    async (targetDir: string) => {
      setLoadStatus('loading');
      try {
        const res = await fetch(`${API_BASE}/api/state/load?dir=${encodeURIComponent(targetDir)}`);
        if (!res.ok) {
          setLoadStatus('error');
          setTimeout(() => setLoadStatus('idle'), 3000);
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `Failed to load workspace: ${targetDir}`);
        }
        const data = await res.json();
        restoreVFSFromFiles(data.files || {}, data.root || targetDir, data.config);

        const updatedActive = useVFSStore.getState().files.find(
          (f) => f.id === useVFSStore.getState().activeFileId
        );
        if (updatedActive && updatedActive.fileType !== 'code') {
          setNodes(updatedActive.nodes || []);
          setEdges(updatedActive.edges || []);
        } else {
          setNodes([]);
          setEdges([]);
        }

        setShapeErrorNodeId(null);
        setNodeErrors({});
        setNodeShapes({});
        setCheckStatus('idle');
        setCheckMsg('');

        setLoadStatus('ok');
        setTimeout(() => setLoadStatus('idle'), 2000);
      } catch (err) {
        setLoadStatus('error');
        setTimeout(() => setLoadStatus('idle'), 3000);
        throw err;
      }
    },
    [restoreVFSFromFiles, setNodes, setEdges, setShapeErrorNodeId, setNodeErrors, setNodeShapes]
  );

  // Sync initial Explorer with default or session-remembered workspace on mount
  useEffect(() => {
    if (didInitialLoadRef.current) return;
    didInitialLoadRef.current = true;
    const initialDir =
      (typeof window !== 'undefined' && sessionStorage.getItem('archide_workspace_path')) ||
      'workspace';
    loadWorkspaceDir(initialDir).catch(() => {
      // Silently ignore if backend is not yet running on boot
    });
  }, [loadWorkspaceDir]);

  /** Save: safely write archide.toml, graphs_dir/*.arch, and sync=true linked .py files */
  const handleSave = async () => {
    setSaveStatus('saving');
    setIsSaving(true);
    try {
      const state = useVFSStore.getState();
      const filesMap: Record<string, any> = {};

      for (const f of state.files) {
        if (f.isPreview) continue;
        const vfsRelPath = getVFSFilePath(f, state.folders);
        const isGraph = f.fileType !== 'code' && f.name.endsWith('.arch') && Array.isArray(f.nodes);
        if (!isGraph) {
          filesMap[vfsRelPath] = f.compiledCode || '';
        } else {
          const isCurrentActive = f.id === state.activeFileId;
          const name = f.name.replace(/\.[^/.]+$/, '');
          filesMap[vfsRelPath] = {
            name,
            nodes: isCurrentActive ? (Array.isArray(nodes) ? nodes : []) : (Array.isArray(f.nodes) ? f.nodes : []),
            edges: isCurrentActive ? (Array.isArray(edges) ? edges : []) : (Array.isArray(f.edges) ? f.edges : []),
            variables: f.variables || [],
          };
        }
      }

      const res = await fetch(`${API_BASE}/api/state/save`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dir: state.workspacePath || 'workspace',
          files: filesMap,
        }),
      });
      if (res.ok) {
        setSaveStatus('ok');
        setTimeout(() => setSaveStatus('idle'), 2500);
      } else {
        setSaveStatus('error');
        setTimeout(() => setSaveStatus('idle'), 3000);
      }
    } catch {
      setSaveStatus('error');
      setTimeout(() => setSaveStatus('idle'), 3000);
    }
  };

  /** Build the multi-graph JSON payload for /api/compile and /api/check */
  const buildPayload = () => {
    const currentNodes = getNodes();
    const currentEdges = getEdges();
    const graphs: Record<string, any> = {};
    const file_paths: Record<string, string> = {};

    const idToPath: Record<string, string> = {};
    for (const f of files) {
      if (f.isPreview || f.fileType === 'code' || !f.name.endsWith('.arch') || !Array.isArray(f.nodes)) continue;
      idToPath[f.id] = resolveFilePath(f, folders, graphsFolderId);
    }

    for (const f of files) {
      if (f.isPreview || f.fileType === 'code' || !f.name.endsWith('.arch') || !Array.isArray(f.nodes)) continue;

      const fullPath = idToPath[f.id];
      file_paths[fullPath] = fullPath;

      const isCurrent = f.id === activeFileId;
      const nList = isCurrent ? (Array.isArray(currentNodes) ? currentNodes : []) : (Array.isArray(f.nodes) ? f.nodes : []);
      const eList = isCurrent ? (Array.isArray(currentEdges) ? currentEdges : []) : (Array.isArray(f.edges) ? f.edges : []);

      const variables = f.variables || [];

      graphs[fullPath] = {
        name: f.name.replace(/\.[^/.]+$/, ''),
        variables,
        parameters: [],
        nodes: nList.map((n) => {
          let cid = (n.data.custom_module_id as string) || '';
          if (cid && idToPath[cid]) {
            cid = idToPath[cid];
          }
          return {
            id: n.id,
            position: n.position || { x: 100, y: 100 },
            data: {
              block_id: n.data.block_id || '',
              label: n.data.label,
              is_functional: n.data.is_functional || false,
              paramValues: n.data.paramValues || {},
              varName: (n.data.varName as string) || '',
              custom_module_id: cid,
            },
          };
        }),
        edges: eList.map((e) => ({
          id: e.id,
          source: e.source,
          sourceHandle: e.sourceHandle || '',
          target: e.target,
          targetHandle: e.targetHandle || '',
        })),
      };
    }

    const entryFile = files.find((f) => f.id === entryFileId);
    const mainGraphPath = entryFile && entryFile.fileType !== 'code'
      ? resolveFilePath(entryFile, folders, graphsFolderId)
      : Object.keys(graphs)[0] || 'main';

    const activeGraphFile = files.find((f) => f.id === activeFileId && f.fileType !== 'code' && !f.isPreview);
    const activeGraphPath = activeGraphFile ? resolveFilePath(activeGraphFile, folders, graphsFolderId) : undefined;

    return {
      main_graph_id: mainGraphPath,
      active_graph_id: activeGraphPath,
      graphs,
      file_paths,
      workspace_dir: workspacePath,
      links: config.links,
      modules: config.modules,
    };
  };

  /** Broadcast payload to the dev tools panel (/dev/payloads) via BroadcastChannel */
  const broadcastPayload = (endpoint: string, reqPayload: any, resPayload: any) => {
    if (typeof window !== 'undefined') {
      try {
        const channel = new BroadcastChannel('archide_payloads');
        channel.postMessage({ endpoint, request: reqPayload, response: resPayload, timestamp: Date.now() });
        channel.close();
      } catch (e) {
        console.error('Broadcast failed', e);
      }
    }
  };

  const applyShapeMismatchDetail = (detail: any) => {
    const errList: any[] = Array.isArray(detail?.errors) && detail.errors.length > 0
      ? detail.errors
      : [detail];
    const errMap: Record<string, string> = {};
    for (const err of errList) {
      if (err?.node_id) {
        errMap[err.node_id] = err.message || 'Shape mismatch';
      }
      if (Array.isArray(err?.call_path)) {
        for (const step of err.call_path) {
          if (step?.node_id && !errMap[step.node_id]) {
            const targetDesc = err.node_label ? `"${err.node_label}"` : (err.node_id || 'node');
            errMap[step.node_id] = `In submodule (${targetDesc}): ${err.message || 'Shape mismatch'}`;
          }
        }
      }
    }
    setShapeErrorNodeId(detail?.node_id || null);
    setNodeErrors(errMap);
  };

  const handleExport = async () => {
    setCompiling(true);
    setShapeErrorNodeId(null);
    setNodeErrors({});
    setCheckMsg('');
    setGeneratedCode('# Compiling via Python Backend Engine...');
    try {
      const payload = buildPayload();

      const danglingNodes: string[] = [];
      for (const [graphId, graphData] of Object.entries(payload.graphs as any)) {
        for (const node of (graphData as any).nodes || []) {
          const pv = node.data?.paramValues || {};
          const params = (node.data?.params as any[]) || [];
          const hasDangling = Object.entries(pv).some(([k, v]) => {
            if (v === null || v === undefined) {
              const pDef = params.find((p: any) => p.name === k);
              if (pDef) {
                return pDef.default !== null && pDef.default !== undefined;
              }
              return !['scalar_a', 'scalar_b', 'padding_idx', 'max_norm'].includes(k);
            }
            return false;
          });
          if (hasDangling) {
            danglingNodes.push(`${node.data?.label || node.id} (in ${graphId})`);
          }
        }
      }
      if (danglingNodes.length > 0) {
        setGeneratedCode(
          `# ⛔ Compile blocked: ${danglingNodes.length} node(s) have unresolved parameters or 'Not Set' fields.\n` +
          `# Please rebind, fill in, or reset the following nodes:\n` +
          danglingNodes.map((n) => `#   • ${n}`).join('\n')
        );
        setCompiling(false);
        setCheckStatus('idle');
        return;
      }

      setCheckStatus('checking');
      const response = await fetch(`${API_BASE}/api/compile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...payload,
          write_to_disk: isSaving,
          output_dir: isSaving ? workspacePath : undefined,
        }),
      });
      const data = await response.json();
      broadcastPayload('/api/compile', payload, data);

      if (response.ok) {
        setCheckStatus('ok');
        setCheckMsg('Compatible ✓');
        setGeneratedCode(
          data.files?.[payload.main_graph_id] ||
            Object.values(data.files || {})[0] ||
            '# Compiled successfully.'
        );
        setShapeErrorNodeId(null);
        setNodeErrors({});
        handleCompiledFiles(
          data.files || {},
          data.linked_files || {},
          payload.active_graph_id || payload.main_graph_id
        );

        setNodeShapes(data.node_shapes ?? {});
        setNodes((nds) =>
          nds.map((n) => {
            const shapes = data.node_shapes?.[n.id];
            const newParams = data.node_params?.[n.id];
            if (!shapes && !newParams) return n;

            const params = (n.data.params as any[]) || [];
            const updatedValues = { ...(n.data.paramValues as any) };
            if (shapes) {
              params.forEach((p: any) => {
                if (p.section === 'shape') {
                  if (p.name === 'output_shape' && shapes['out']) updatedValues['output_shape'] = JSON.stringify(shapes['out']);
                  if (p.name === 'input_shape' && shapes['in']) updatedValues['input_shape'] = JSON.stringify(shapes['in']);
                }
              });
            }
            return { ...n, data: { ...n.data, paramValues: updatedValues, inferredShapes: shapes, inferredParams: newParams } };
          })
        );
      } else {
        setCheckStatus('error');
        const partialShapes = data.detail?.node_shapes ?? {};
        setNodeShapes(partialShapes);
        setNodes((nds) =>
          nds.map((n) => {
            const shapes = partialShapes[n.id];
            const updatedValues = { ...(n.data.paramValues as any) };
            delete updatedValues['output_shape'];
            delete updatedValues['input_shape'];
            return {
              ...n,
              data: { ...n.data, paramValues: updatedValues, inferredShapes: shapes, inferredParams: undefined },
            };
          })
        );

        if (data.detail?.error === 'ShapeMismatch') {
          applyShapeMismatchDetail(data.detail);
          const errList: any[] = Array.isArray(data.detail.errors) && data.detail.errors.length > 0
            ? data.detail.errors
            : [data.detail];
          const msgLines = errList.map(
            (e: any) => `# ❌ Shape Mismatch at "${e.node_label || e.node_id}"${e.graph_id ? ` (${e.graph_id})` : ''}:\n# ${e.message}`
          );
          setGeneratedCode(msgLines.join('\n\n'));
          const extra = errList.length > 1 ? ` (+${errList.length - 1} more)` : '';
          setCheckMsg(`${data.detail.message}${extra}`);
        } else {
          setGeneratedCode(`# ❌ Compiler Error:\n# ${JSON.stringify(data.detail)}`);
          setCheckMsg(typeof data.detail === 'string' ? data.detail : 'Compiler Error');
        }
      }
    } catch (err: any) {
      setCheckStatus('error');
      setCheckMsg(`Cannot reach backend: ${err.message}`);
      setNodeShapes({});
      setNodes((nds) =>
        nds.map((n) => {
          const updatedValues = { ...(n.data.paramValues as any) };
          delete updatedValues['output_shape'];
          delete updatedValues['input_shape'];
          return {
            ...n,
            data: { ...n.data, paramValues: updatedValues, inferredShapes: undefined, inferredParams: undefined },
          };
        })
      );
      setGeneratedCode(`# ❌ Network Error:\n# Could not reach backend: ${err.message}`);
    } finally {
      setCompiling(false);
    }
  };

  const handleCheck = async () => {
    setCheckStatus('checking');
    setCheckMsg('');
    setShapeErrorNodeId(null);
    setNodeErrors({});
    try {
      const payload = buildPayload();
      const response = await fetch(`${API_BASE}/api/check`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      broadcastPayload('/api/check', payload, data);

      if (response.ok) {
        setCheckStatus('ok');
        setCheckMsg('Compatible ✓');
        setNodeErrors({});
        setNodeShapes(data.node_shapes ?? {});
        setNodes((nds) =>
          nds.map((n) => {
            const shapes = data.node_shapes?.[n.id];
            const newParams = data.node_params?.[n.id];
            if (!shapes && !newParams) return n;

            const params = (n.data.params as any[]) || [];
            const updatedValues = { ...(n.data.paramValues as any) };
            if (shapes) {
              params.forEach((p: any) => {
                if (p.section === 'shape') {
                  if (p.name === 'output_shape' && shapes['out']) updatedValues['output_shape'] = JSON.stringify(shapes['out']);
                  if (p.name === 'input_shape' && shapes['in']) updatedValues['input_shape'] = JSON.stringify(shapes['in']);
                }
              });
            }
            return { ...n, data: { ...n.data, paramValues: updatedValues, inferredShapes: shapes, inferredParams: newParams } };
          })
        );
      } else {
        setCheckStatus('error');
        const partialShapes = data.detail?.node_shapes ?? {};
        setNodeShapes(partialShapes);
        setNodes((nds) =>
          nds.map((n) => {
            const shapes = partialShapes[n.id];
            const updatedValues = { ...(n.data.paramValues as any) };
            delete updatedValues['output_shape'];
            delete updatedValues['input_shape'];
            return {
              ...n,
              data: { ...n.data, paramValues: updatedValues, inferredShapes: shapes, inferredParams: undefined },
            };
          })
        );
        if (data.detail?.error === 'ShapeMismatch') {
          applyShapeMismatchDetail(data.detail);
          const errList: any[] = Array.isArray(data.detail.errors) && data.detail.errors.length > 0
            ? data.detail.errors
            : [data.detail];
          const extra = errList.length > 1 ? ` (+${errList.length - 1} more)` : '';
          setCheckMsg(`${data.detail.message}${extra}`);
        } else {
          const errMsg = typeof data.detail === 'string' ? data.detail : data.detail?.message;
          setCheckMsg(errMsg || 'Shape mismatch detected.');
        }
      }
    } catch (err: any) {
      setCheckStatus('error');
      setNodeShapes({});
      setNodes((nds) =>
        nds.map((n) => {
          const updatedValues = { ...(n.data.paramValues as any) };
          delete updatedValues['output_shape'];
          delete updatedValues['input_shape'];
          return {
            ...n,
            data: { ...n.data, paramValues: updatedValues, inferredShapes: undefined, inferredParams: undefined },
          };
        })
      );
      setCheckMsg(`Cannot reach backend: ${err.message}`);
    }
  };

  const handleReset = () => {
    if (confirm('Clear the canvas?')) {
      setNodes([]);
      setEdges([]);
      setShapeErrorNodeId(null);
      setNodeShapes({});
      setGeneratedCode('');
      setCheckStatus('idle');
      setCheckMsg('');
    }
  };

  const checkBtnClass = {
    idle: 'text-[#888] hover:text-[#d4d4d4] border-[#363636] hover:border-[#505050] bg-[#252525]',
    checking: 'text-[#555] border-[#363636] bg-[#1e1e1e] cursor-not-allowed',
    ok: 'text-[#4ade80] border-[#4ade80]/50 bg-[#4ade80]/10',
    error: 'text-[#e54545] border-[#e54545]/50 bg-[#e54545]/10',
  }[checkStatus];

  const workspaceShortName = workspacePath.replace(/\\/g, '/').split('/').filter(Boolean).pop() || 'workspace';

  return (
    <>
      <header
        className="flex items-center justify-between px-4 py-0 z-20 flex-shrink-0"
        style={{ height: 40, background: '#1e1e1e', borderBottom: '1px solid #363636' }}
      >
        {/* Brand & Workspace Indicator */}
        <div className="flex items-center gap-2.5">
          <div className="w-5 h-5 rounded-sm bg-[#2d8cf0] flex items-center justify-center">
            <Layers className="w-3 h-3 text-white" />
          </div>
          <span className="text-[13px] font-semibold text-[#d4d4d4] tracking-tight">ArchiDE</span>
          <span className="text-[10px] font-mono text-[#555] border border-[#363636] px-1.5 py-px rounded-sm">PyTorch</span>
          <button
            onClick={() => setPickerOpen(true)}
            title={`Active workspace: ${workspacePath}\nClick to open another folder`}
            className="flex items-center gap-1.5 text-[11px] font-mono text-[#aaa] hover:text-white bg-[#252525] hover:bg-[#2d2d2d] border border-[#363636] px-2 py-0.5 rounded-sm ml-1 transition-colors max-w-[200px]"
          >
            <FolderOpen className="w-3 h-3 text-[#d4af37] shrink-0" />
            <span className="truncate">{workspaceShortName}</span>
          </button>
        </div>

        {/* Status + actions */}
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-mono text-[#666]">
            {nodes.length} layers · {edges.length} edges
          </span>
          <div className="w-px h-4 bg-[#363636]" />
          {checkMsg && (
            <span className={`text-[10px] pr-1 ${checkStatus === 'ok' ? 'text-[#4ade80]' : 'text-[#e54545]'}`}>
              {checkMsg}
            </span>
          )}
          {lastCompiledFileId && (
            <button
              onClick={() => switchFile(lastCompiledFileId)}
              title="Open generated Python code / preview tab"
              className="flex items-center gap-1 text-[10.5px] text-[#38bdf8] hover:text-white bg-[#17293a] hover:bg-[#1e374f] border border-[#2d8cf0]/40 px-2 py-0.5 rounded-sm transition-colors"
            >
              <FileCode2 className="w-3 h-3" />
              View Code
            </button>
          )}
          <button
            suppressHydrationWarning
            onClick={handleCheck}
            disabled={checkStatus === 'checking'}
            className={`flex items-center gap-1.5 text-[11px] font-medium transition-colors px-2 py-1 rounded-sm border ${checkBtnClass}`}
          >
            {checkStatus === 'checking' ? 'Checking...' : 'Check Shapes'}
          </button>
          <button
            suppressHydrationWarning
            onClick={handleReset}
            className="flex items-center gap-1.5 text-[11px] text-[#888] hover:text-[#e2e2e2] transition-colors px-2 py-1 rounded-sm hover:bg-[#2a2a2a] ml-1"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
          <button
            suppressHydrationWarning
            onClick={handleExport}
            disabled={compiling}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium transition-colors ${
              compiling
                ? 'bg-[#2a2a2a] text-[#888]'
                : 'bg-[#2d8cf0] hover:bg-[#3b9cff] text-white'
            }`}
          >
            {compiling ? <RotateCcw className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {compiling ? 'Compiling...' : 'Compile'}
          </button>

          {/* Save button */}
          <button
            suppressHydrationWarning
            onClick={handleSave}
            disabled={saveStatus === 'saving'}
            title={`Safely save graphs & archide.toml (plus synced .py links) to: ${workspacePath}`}
            className={`flex items-center gap-1.5 text-[11px] transition-colors px-2.5 py-1.5 rounded-sm border ml-1 ${
              saveStatus === 'ok'
                ? 'text-[#4ade80] border-[#4ade80]/50 bg-[#4ade80]/10'
                : saveStatus === 'error'
                ? 'text-[#e54545] border-[#e54545]/50 bg-[#e54545]/10'
                : saveStatus === 'saving'
                ? 'text-[#555] border-[#363636] bg-[#1e1e1e] cursor-not-allowed'
                : 'text-[#888] hover:text-[#e2e2e2] hover:bg-[#2a2a2a] border-[#3a3a3a]'
            }`}
          >
            <Save className="w-3.5 h-3.5" />
            {saveStatus === 'saving' ? 'Saving…' : saveStatus === 'ok' ? 'Saved ✓' : 'Save'}
          </button>

          {/* Load button (opens directory picker modal) */}
          <button
            suppressHydrationWarning
            onClick={() => setPickerOpen(true)}
            disabled={loadStatus === 'loading'}
            title={`Load workspace folder (current: ${workspacePath})`}
            className={`flex items-center gap-1.5 text-[11px] transition-colors px-2.5 py-1.5 rounded-sm border ${
              loadStatus === 'ok'
                ? 'text-[#4ade80] border-[#4ade80]/50 bg-[#4ade80]/10'
                : loadStatus === 'error'
                ? 'text-[#e54545] border-[#e54545]/50 bg-[#e54545]/10'
                : loadStatus === 'loading'
                ? 'text-[#555] border-[#363636] bg-[#1e1e1e] cursor-not-allowed'
                : 'text-[#888] hover:text-[#e2e2e2] hover:bg-[#2a2a2a] border-[#3a3a3a]'
            }`}
          >
            <FolderOpen className="w-3.5 h-3.5" />
            {loadStatus === 'loading' ? 'Loading…' : loadStatus === 'ok' ? 'Loaded ✓' : 'Load'}
          </button>

          {process.env.NODE_ENV === 'development' && (
            <button
              onClick={() => window.open('/dev/payloads', '_blank')}
              className="flex items-center gap-1.5 text-[11px] text-[#888] hover:text-[#e2e2e2] transition-colors px-2 py-1.5 rounded-sm hover:bg-[#2a2a2a] ml-1 border border-[#3a3a3a]"
              title="Open Dev Tools"
            >
              <Bug className="w-3.5 h-3.5" />
              Debug
            </button>
          )}
        </div>
      </header>

      <WorkspaceModal
        isOpen={pickerOpen}
        currentPath={workspacePath}
        onClose={() => setPickerOpen(false)}
        onSelectWorkspace={loadWorkspaceDir}
      />
    </>
  );
}
