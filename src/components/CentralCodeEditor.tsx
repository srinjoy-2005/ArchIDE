"use client";

/**
 * src/components/CentralCodeEditor.tsx
 *
 * Full-workspace Python & TOML code viewer and bi-directional editor.
 * Features:
 * - Editable code surface with line numbers and tab indentation support
 * - "Sync to Graph" (Decompile) action creating mirrored .arch + [[links]] in archide.toml
 * - Clear Link / Protection badges (`🔒 Protected`, `⚡ Live Synced`, `Unlinked`, `Preview Only`)
 * - 1-click toggle for link sync, jump to graph, unlink, or Link & Export for previews
 */

import React, { useState, useEffect, useRef } from 'react';
import {
  Copy,
  Check,
  Download,
  FileCode,
  Sparkles,
  RefreshCw,
  AlertTriangle,
  ArrowRight,
  Lock,
  Zap,
  Unlink,
  Link2,
} from 'lucide-react';
import { useEditorStore, useVFSStore } from '../lib/store';
import { API_BASE } from '../lib/constants';
import { getVFSFilePath } from '../lib/utils';
import { normalizeRelPath, stripGraphsPrefix } from '../lib/tomlConfig';

const MAX_HISTORY_PER_FILE = 50;
interface FileHistory {
  past: string[];
  future: string[];
}
const fileHistoryMap = new Map<string, FileHistory>();

function getFileHistory(fileId: string): FileHistory {
  let entry = fileHistoryMap.get(fileId);
  if (!entry) {
    entry = { past: [], future: [] };
    fileHistoryMap.set(fileId, entry);
  }
  return entry;
}

function pushHistorySnapshot(fileId: string, previousContent: string) {
  const hist = getFileHistory(fileId);
  if (hist.past.length > 0 && hist.past[hist.past.length - 1] === previousContent) {
    return;
  }
  hist.past.push(previousContent);
  if (hist.past.length > MAX_HISTORY_PER_FILE) {
    hist.past.shift();
  }
  hist.future = [];
}

export function CentralCodeEditor() {
  const generatedCode = useEditorStore((s) => s.generatedCode);
  const setNodeShapes = useEditorStore((s) => s.setNodeShapes);
  const setNodeErrors = useEditorStore((s) => s.setNodeErrors);
  const setShapeErrorNodeId = useEditorStore((s) => s.setShapeErrorNodeId);

  const activeFileId = useVFSStore((s) => s.activeFileId);
  const files = useVFSStore((s) => s.files);
  const folders = useVFSStore((s) => s.folders);
  const config = useVFSStore((s) => s.config);
  const workspacePath = useVFSStore((s) => s.workspacePath);
  const updateFileCode = useVFSStore((s) => s.updateFileCode);
  const applyDecompiledGraphs = useVFSStore((s) => s.applyDecompiledGraphs);
  const toggleLinkSync = useVFSStore((s) => s.toggleLinkSync);
  const removeLink = useVFSStore((s) => s.removeLink);
  const linkGraphToPython = useVFSStore((s) => s.linkGraphToPython);
  const switchFile = useVFSStore((s) => s.switchFile);

  const activeFile = files.find((f) => f.id === activeFileId);

  const [copied, setCopied] = useState(false);
  const [isDecompiling, setIsDecompiling] = useState(false);
  const [showLinkInput, setShowLinkInput] = useState(false);
  const [linkTargetInput, setLinkTargetInput] = useState('');
  const [decompileStatus, setDecompileStatus] = useState<{
    type: 'idle' | 'success' | 'warning' | 'error';
    message?: string;
    targetGraphId?: string;
  }>({ type: 'idle' });

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const gutterRef = useRef<HTMLDivElement>(null);

  const initialCode =
    activeFile?.compiledCode ??
    generatedCode ??
    `import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n    def __init__(self, in_features: int = 64, out_features: int = 10):\n        super().__init__()\n        self.fc = nn.Linear(in_features, out_features)\n\n    def forward(self, x):\n        return self.fc(x)\n`;

  const [code, setCode] = useState(initialCode);

  useEffect(() => {
    const updated = activeFile?.compiledCode ?? generatedCode ?? '';
    if (updated !== undefined) {
      setCode(updated);
    }
    setDecompileStatus({ type: 'idle' });
    setShowLinkInput(false);
  }, [activeFileId, activeFile?.compiledCode, generatedCode]);

  const handleCodeChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const newCode = e.target.value;
    if (activeFileId) {
      pushHistorySnapshot(activeFileId, code);
      updateFileCode(activeFileId, newCode);
    }
    setCode(newCode);
    if (decompileStatus.type !== 'idle') {
      setDecompileStatus({ type: 'idle' });
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    const modKey = e.ctrlKey || e.metaKey;

    if (modKey && !e.shiftKey && e.key.toLowerCase() === 'z') {
      if (!activeFileId) return;
      const hist = getFileHistory(activeFileId);
      if (hist.past.length > 0) {
        e.preventDefault();
        const prev = hist.past.pop()!;
        hist.future.push(code);
        if (hist.future.length > MAX_HISTORY_PER_FILE) hist.future.shift();
        setCode(prev);
        updateFileCode(activeFileId, prev);
      }
      return;
    }

    if (modKey && ((e.shiftKey && e.key.toLowerCase() === 'z') || (!e.shiftKey && e.key.toLowerCase() === 'y'))) {
      if (!activeFileId) return;
      const hist = getFileHistory(activeFileId);
      if (hist.future.length > 0) {
        e.preventDefault();
        const next = hist.future.pop()!;
        hist.past.push(code);
        if (hist.past.length > MAX_HISTORY_PER_FILE) hist.past.shift();
        setCode(next);
        updateFileCode(activeFileId, next);
      }
      return;
    }

    if (e.key === 'Tab') {
      e.preventDefault();
      const target = e.currentTarget;
      const start = target.selectionStart;
      const end = target.selectionEnd;
      const val = target.value;
      const updated = val.substring(0, start) + '    ' + val.substring(end);
      if (activeFileId) {
        pushHistorySnapshot(activeFileId, val);
        updateFileCode(activeFileId, updated);
      }
      setCode(updated);
      setTimeout(() => {
        target.selectionStart = target.selectionEnd = start + 4;
      }, 0);
    }
    if (modKey && e.key === 'Enter') {
      e.preventDefault();
      handleDecompile();
    }
  };

  const handleScroll = () => {
    if (textareaRef.current && gutterRef.current) {
      gutterRef.current.scrollTop = textareaRef.current.scrollTop;
    }
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const fileName = activeFile?.name || 'model.py';
    const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    a.click();
    URL.revokeObjectURL(url);
  };

  /** Decompiles current Python code into mirrored .arch + [[links]] in archide.toml */
  const handleDecompile = async () => {
    if (!code.trim() || isDecompiling) return;

    setIsDecompiling(true);
    setDecompileStatus({ type: 'idle' });

    try {
      const fileName = activeFile?.name || 'main.py';
      const relPath =
        activeFile && !activeFile.isPreview && fileName.endsWith('.py')
          ? normalizeRelPath(getVFSFilePath(activeFile, folders))
          : undefined;

      const response = await fetch(`${API_BASE}/api/decompile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          code,
          file_name: fileName,
          rel_path: relPath,
          workspace_dir: workspacePath,
          validate_graph: true,
        }),
      });

      const data = await response.json();

      if (data.success && data.graphs) {
        const primaryKey = data.main_graph_id || fileName.replace(/\.py$/, '');
        const primaryGraphFileId = applyDecompiledGraphs(relPath || null, primaryKey, data.graphs);

        setNodeShapes(data.node_shapes ?? {});
        const shapeErrors: any[] = Array.isArray(data.shape_errors) ? data.shape_errors : [];
        if (shapeErrors.length > 0) {
          const errMap: Record<string, string> = {};
          for (const err of shapeErrors) {
            if (err?.node_id) errMap[err.node_id] = err.message || 'Shape mismatch';
            if (Array.isArray(err?.call_path)) {
              for (const step of err.call_path) {
                if (step?.node_id && !errMap[step.node_id]) {
                  const targetDesc = err.node_label ? `"${err.node_label}"` : (err.node_id || 'node');
                  errMap[step.node_id] = `In submodule (${targetDesc}): ${err.message || 'Shape mismatch'}`;
                }
              }
            }
          }
          setShapeErrorNodeId(shapeErrors[0]?.node_id || null);
          setNodeErrors(errMap);
        } else {
          setShapeErrorNodeId(null);
          setNodeErrors({});
        }

        const graphKeys = Object.keys(data.graphs);
        if (shapeErrors.length > 0) {
          const firstMsg = shapeErrors[0]?.message || 'Shape mismatch detected';
          const extra = shapeErrors.length > 1 ? ` (+${shapeErrors.length - 1} more)` : '';
          setDecompileStatus({
            type: 'warning',
            message: `Decompiled ${graphKeys.length} class${graphKeys.length > 1 ? 'es' : ''}, but shape validation flagged: ${firstMsg}${extra}`,
            targetGraphId: primaryGraphFileId || undefined,
          });
        } else {
          const linkNote = relPath ? ` Linked (${data.primary_arch_path || primaryKey + '.arch'}, protected 🔒).` : '';
          setDecompileStatus({
            type: 'success',
            message: `Decompiled ${graphKeys.length} model class${graphKeys.length > 1 ? 'es' : ''}!${linkNote}`,
            targetGraphId: primaryGraphFileId || undefined,
          });
        }
      } else {
        setDecompileStatus({
          type: 'error',
          message: data.error || 'Decompiler could not parse Python code into an nn.Module graph.',
        });
      }
    } catch (err: any) {
      setDecompileStatus({
        type: 'error',
        message: err.message || 'Failed to connect to backend decompiler API.',
      });
    } finally {
      setIsDecompiling(false);
    }
  };

  const lines = code.split('\n');
  const isJson = activeFile?.name?.endsWith('.json');
  const isToml = activeFile?.name?.endsWith('.toml');
  const isPreview = Boolean(activeFile?.isPreview);
  const isPython = !isJson && !isToml;

  const activeRelPath = activeFile && !isPreview ? normalizeRelPath(getVFSFilePath(activeFile, folders)) : '';
  const activeLink = isPython && activeRelPath
    ? config.links.find((l) => normalizeRelPath(l.python) === activeRelPath)
    : undefined;
  const linkedGraphFile = activeLink
    ? files.find((f) => !f.isPreview && normalizeRelPath(getVFSFilePath(f, folders)) === normalizeRelPath(activeLink.arch))
    : undefined;

  // For preview tab: locate source graph file so user can Link & Export
  const previewGraphFile = isPreview && activeFile?.previewForGraphId
    ? files.find(
        (f) =>
          !f.isPreview &&
          f.fileType !== 'code' &&
          stripGraphsPrefix(getVFSFilePath(f, folders), config.graphsDir) === activeFile.previewForGraphId
      )
    : undefined;

  const handleOpenLinkExport = () => {
    const defaultTarget = activeFile?.previewForGraphId ? `${activeFile.previewForGraphId}.py` : 'model.py';
    setLinkTargetInput(defaultTarget);
    setShowLinkInput(true);
  };

  const handleConfirmLinkExport = () => {
    if (!previewGraphFile || !linkTargetInput.trim()) return;
    linkGraphToPython(previewGraphFile.id, linkTargetInput.trim(), true, code);
    setShowLinkInput(false);
  };

  const badgeLabel = isJson ? 'JSON IR' : isToml ? 'TOML Config' : isPreview ? 'Preview Only' : 'PyTorch 2.x';

  return (
    <div className="flex-1 flex flex-col h-full bg-[#181818] overflow-hidden select-text">
      {/* Code Editor Toolbar */}
      <div
        className="flex items-center justify-between px-4 flex-shrink-0 bg-[#1e1e1e] border-b border-[#282828] gap-2"
        style={{ height: 40 }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <FileCode className="w-4 h-4 text-[#eab308] shrink-0" />
          <span className="text-[12px] font-mono text-[#d4d4d4] font-medium truncate">
            {activeRelPath || activeFile?.name || 'model.py'}
          </span>
          <span className="text-[10px] text-[#888888] bg-[#262626] px-1.5 py-0.5 rounded shrink-0">
            {badgeLabel}
          </span>

          {/* Link / Protection Status Pill */}
          {isPreview ? (
            <span
              className="text-[10px] text-[#38bdf8] bg-[#16283a] border border-[#2d8cf0]/40 px-2 py-0.5 rounded shrink-0"
              title="Compiled in memory only — disk .py files were not modified"
            >
              Not written to disk
            </span>
          ) : isPython && activeLink ? (
            <div className="flex items-center gap-1 shrink-0">
              <button
                onClick={() => toggleLinkSync(activeLink.id)}
                title={
                  activeLink.sync
                    ? 'Live Synced: Compile + Save overwrites this .py file. Click to protect.'
                    : 'Protected Reference: Compile previews instead of overwriting this .py file. Click to enable Live Sync.'
                }
                className={`flex items-center gap-1 px-2 py-0.5 rounded text-[10.5px] font-medium border transition-colors ${
                  activeLink.sync
                    ? 'bg-[#142738] border-[#2d8cf0]/50 text-[#38bdf8] hover:bg-[#1a334a]'
                    : 'bg-[#2a2211] border-[#d97706]/40 text-[#fbbf24] hover:bg-[#3a2f16]'
                }`}
              >
                {activeLink.sync ? <Zap className="w-3 h-3" /> : <Lock className="w-3 h-3" />}
                <span>{activeLink.sync ? 'Live Synced' : 'Protected'}</span>
              </button>
              {linkedGraphFile && (
                <button
                  onClick={() => switchFile(linkedGraphFile.id)}
                  title={`Open linked graph: ${activeLink.arch}`}
                  className="flex items-center gap-1 px-1.5 py-0.5 rounded text-[10.5px] bg-[#252525] hover:bg-[#303030] border border-[#383838] text-[#ccc]"
                >
                  <span>Graph</span>
                  <ArrowRight className="w-3 h-3" />
                </button>
              )}
              <button
                onClick={() => removeLink(activeLink.id)}
                title="Unlink this .py from its .arch graph"
                className="p-1 rounded text-[#777] hover:text-[#f87171] hover:bg-[#2a2a2a]"
              >
                <Unlink className="w-3 h-3" />
              </button>
            </div>
          ) : isPython && !isPreview ? (
            <span
              className="text-[10px] text-[#777] bg-[#222] border border-[#333] px-1.5 py-0.5 rounded shrink-0"
              title="Unlinked user source file — never modified by ArchIDE"
            >
              Unlinked
            </span>
          ) : null}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {/* Preview tab: Link & Export to disk .py */}
          {isPreview && previewGraphFile && (
            showLinkInput ? (
              <div className="flex items-center gap-1">
                <input
                  autoFocus
                  value={linkTargetInput}
                  onChange={(e) => setLinkTargetInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') handleConfirmLinkExport();
                    if (e.key === 'Escape') setShowLinkInput(false);
                  }}
                  placeholder="path/to/model.py"
                  className="bg-[#111] border border-[#2d8cf0] rounded px-2 py-0.5 text-[11px] font-mono text-[#e2e2e2] w-44 outline-none"
                />
                <button
                  onClick={handleConfirmLinkExport}
                  className="px-2 py-1 text-[11px] bg-[#2d8cf0] hover:bg-[#3b9cff] text-white rounded font-medium"
                >
                  Create Link
                </button>
              </div>
            ) : (
              <button
                onClick={handleOpenLinkExport}
                className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded bg-[#183149] hover:bg-[#1f4161] text-[#38bdf8] border border-[#2d8cf0]/40"
              >
                <Link2 className="w-3.5 h-3.5" />
                Link &amp; Export .py…
              </button>
            )
          )}

          {/* Decompile to Graph Action Button */}
          {isPython && !isPreview && (
            <button
              onClick={handleDecompile}
              disabled={isDecompiling}
              title="Decompile Python code to mirrored .arch Graph + Link (Ctrl+Enter)"
              className={`flex items-center gap-1.5 px-3 py-1 text-[11px] font-medium rounded transition-all shadow-sm ${
                isDecompiling
                  ? 'bg-[#2a2a2a] text-[#777777] cursor-wait'
                  : 'bg-[#1e3a2b] hover:bg-[#254b37] text-[#4ade80] border border-[#2d5d42] active:scale-[0.98]'
              }`}
            >
              {isDecompiling ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              <span>{isDecompiling ? 'Decompiling AST...' : 'Sync to Graph'}</span>
            </button>
          )}

          <div className="h-4 w-[1px] bg-[#333333] mx-0.5" />

          <button
            onClick={handleCopy}
            title="Copy code to clipboard"
            className="flex items-center gap-1 px-2.5 py-1 text-[11px] text-[#999] hover:text-[#f0f0f0] bg-[#252525] hover:bg-[#303030] rounded transition-colors"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-[#4ade80]" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied' : 'Copy'}
          </button>
          <button
            onClick={handleDownload}
            title="Download file"
            className="flex items-center gap-1 px-2.5 py-1 text-[11px] text-[#999] hover:text-[#f0f0f0] bg-[#252525] hover:bg-[#303030] rounded transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            Download
          </button>
        </div>
      </div>

      {/* Decompiler Feedback Notification Banner */}
      {decompileStatus.type === 'success' && (
        <div className="flex items-center justify-between px-4 py-2 bg-[#122b1e] border-b border-[#1d4a32] text-[#4ade80] text-[12px]">
          <div className="flex items-center gap-2">
            <Check className="w-4 h-4 text-[#4ade80]" />
            <span>{decompileStatus.message}</span>
          </div>
          {decompileStatus.targetGraphId && (
            <button
              onClick={() => switchFile(decompileStatus.targetGraphId!)}
              className="flex items-center gap-1 text-[11px] bg-[#1a402b] hover:bg-[#235338] px-2.5 py-0.5 rounded text-[#e0e0e0] font-medium transition-colors"
            >
              Open Graph Tab <ArrowRight className="w-3 h-3" />
            </button>
          )}
        </div>
      )}

      {decompileStatus.type === 'warning' && (
        <div className="flex items-center justify-between gap-3 px-4 py-2 bg-[#2b210e] border-b border-[#5c4316] text-[#fbbf24] text-[12px]">
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 flex-shrink-0 text-[#f59e0b]" />
            <span className="truncate" title={decompileStatus.message}>{decompileStatus.message}</span>
          </div>
          {decompileStatus.targetGraphId && (
            <button
              onClick={() => switchFile(decompileStatus.targetGraphId!)}
              className="flex items-center gap-1 text-[11px] bg-[#453110] hover:bg-[#5c4215] px-2.5 py-0.5 rounded text-[#fde68a] font-medium transition-colors shrink-0"
            >
              Inspect in Graph <ArrowRight className="w-3 h-3" />
            </button>
          )}
        </div>
      )}

      {decompileStatus.type === 'error' && (
        <div className="flex items-start gap-2 px-4 py-2 bg-[#311515] border-b border-[#5a2424] text-[#f87171] text-[12px]">
          <AlertTriangle className="w-4 h-4 mt-0.5 flex-shrink-0 text-[#f87171]" />
          <div className="flex-1">
            <span className="font-semibold">Decompiler Error: </span>
            <span className="font-mono text-[11.5px]">{decompileStatus.message}</span>
          </div>
        </div>
      )}

      {/* Code Editor Surface with Synchronized Line Numbers */}
      <div className="flex-1 flex overflow-hidden font-mono text-[12px] leading-[20px] bg-[#141414] relative">
        <div
          ref={gutterRef}
          className="py-3 px-3 text-right text-[#4a4a4a] select-none bg-[#161616] border-r border-[#222222] min-w-[48px] overflow-hidden"
        >
          {lines.map((_, idx) => (
            <div key={idx} className="h-[20px]">
              {idx + 1}
            </div>
          ))}
        </div>

        <div className="flex-1 relative h-full">
          <textarea
            ref={textareaRef}
            value={code}
            onChange={handleCodeChange}
            onKeyDown={handleKeyDown}
            onScroll={handleScroll}
            spellCheck={false}
            className="w-full h-full p-3 font-mono text-[12.5px] leading-[20px] text-[#9cdcfe] bg-[#141414] resize-none outline-none overflow-auto border-none focus:ring-0 whitespace-pre"
            style={{ tabSize: 4 }}
          />
        </div>
      </div>
    </div>
  );
}
