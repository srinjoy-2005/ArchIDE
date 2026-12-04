"use client";

import React, { useState, useEffect, useCallback } from 'react';
import {
  FolderOpen,
  Folder as FolderIcon,
  ArrowUp,
  X,
  HardDrive,
  FileCode2,
  Check,
  RefreshCw,
} from 'lucide-react';
import { API_BASE } from '../lib/constants';

interface DirEntry {
  name: string;
  path: string;
  has_toml: boolean;
}

interface WorkspaceModalProps {
  isOpen: boolean;
  currentPath: string;
  onClose: () => void;
  onSelectWorkspace: (dirPath: string) => Promise<void> | void;
}

export function WorkspaceModal({
  isOpen,
  currentPath,
  onClose,
  onSelectWorkspace,
}: WorkspaceModalProps) {
  const [browsePath, setBrowsePath] = useState(currentPath || '');
  const [inputPath, setInputPath] = useState(currentPath || 'workspace');
  const [dirs, setDirs] = useState<DirEntry[]>([]);
  const [drives, setDrives] = useState<string[]>([]);
  const [parentPath, setParentPath] = useState<string | null>(null);
  const [stats, setStats] = useState<{ hasToml: boolean; pyCount: number; archCount: number }>({
    hasToml: false,
    pyCount: 0,
    archCount: 0,
  });
  const [loadingList, setLoadingList] = useState(false);
  const [pickingNative, setPickingNative] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const fetchDirectoryList = useCallback(async (targetPath?: string) => {
    setLoadingList(true);
    setErrorMsg('');
    try {
      const qs = targetPath ? `?path=${encodeURIComponent(targetPath)}` : '';
      const res = await fetch(`${API_BASE}/api/fs/list${qs}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setErrorMsg(err.detail || 'Could not list directory');
        return;
      }
      const data = await res.json();
      setBrowsePath(data.current);
      setInputPath(data.current);
      setParentPath(data.parent || null);
      setDirs(Array.isArray(data.dirs) ? data.dirs : []);
      setDrives(Array.isArray(data.drives) ? data.drives : []);
      setStats({
        hasToml: Boolean(data.has_toml),
        pyCount: Number(data.py_count || 0),
        archCount: Number(data.arch_count || 0),
      });
    } catch (e: any) {
      setErrorMsg(e.message || 'Backend unreachable');
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    if (isOpen) {
      fetchDirectoryList(currentPath && currentPath !== 'workspace' ? currentPath : 'workspace');
    }
  }, [isOpen, currentPath, fetchDirectoryList]);

  if (!isOpen) return null;

  const handleNativePick = async () => {
    setPickingNative(true);
    setErrorMsg('');
    try {
      const res = await fetch(
        `${API_BASE}/api/fs/pick${browsePath ? `?initial_dir=${encodeURIComponent(browsePath)}` : ''}`,
        { method: 'POST' }
      );
      const data = await res.json();
      if (data.picked && data.path) {
        await fetchDirectoryList(data.path);
      } else if (data.error) {
        setErrorMsg(`Native picker unavailable: ${data.error}`);
      }
    } catch (e: any) {
      setErrorMsg(e.message || 'Failed to open native folder picker');
    } finally {
      setPickingNative(false);
    }
  };

  const handleUseDefault = async () => {
    setErrorMsg('');
    try {
      const res = await fetch(`${API_BASE}/api/fs/default`);
      if (res.ok) {
        const data = await res.json();
        await fetchDirectoryList(data.path);
        return;
      }
    } catch {
      // Fallback below
    }
    await fetchDirectoryList('workspace');
  };

  const handleConfirm = async () => {
    const target = inputPath.trim();
    if (!target) return;
    setSubmitting(true);
    setErrorMsg('');
    try {
      await onSelectWorkspace(target);
      onClose();
    } catch (e: any) {
      setErrorMsg(e.message || 'Failed to load workspace');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-[1px]"
      onClick={onClose}
    >
      <div
        className="w-[560px] max-w-[94vw] bg-[#191919] border border-[#343434] rounded-md shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 bg-[#1e1e1e] border-b border-[#2e2e2e]">
          <div className="flex items-center gap-2">
            <FolderOpen className="w-4 h-4 text-[#2d8cf0]" />
            <span className="text-[13px] font-semibold text-[#e5e5e5]">Open Workspace Folder</span>
          </div>
          <button
            onClick={onClose}
            className="p-1 text-[#777] hover:text-[#e5e5e5] rounded hover:bg-[#2a2a2a]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Quick Actions & Path Bar */}
        <div className="p-3 border-b border-[#262626] space-y-2.5 bg-[#161616]">
          <div className="flex items-center gap-2">
            <input
              value={inputPath}
              onChange={(e) => setInputPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') fetchDirectoryList(inputPath);
              }}
              placeholder="Enter folder path (e.g. D:/ML/MyProject)"
              className="flex-1 bg-[#111] border border-[#383838] focus:border-[#2d8cf0] rounded px-2.5 py-1.5 text-[12px] font-mono text-[#d4d4d4] outline-none"
            />
            <button
              onClick={() => fetchDirectoryList(inputPath)}
              className="px-2.5 py-1.5 text-[11px] bg-[#252525] hover:bg-[#303030] border border-[#3a3a3a] rounded text-[#ccc]"
              title="Inspect path"
            >
              Go
            </button>
          </div>

          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-1.5">
              <button
                onClick={handleNativePick}
                disabled={pickingNative}
                className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] bg-[#252525] hover:bg-[#303030] border border-[#3a3a3a] rounded text-[#d4d4d4]"
              >
                <FolderOpen className="w-3.5 h-3.5 text-[#eab308]" />
                {pickingNative ? 'Opening OS Picker…' : 'Browse OS Folder…'}
              </button>
              <button
                onClick={handleUseDefault}
                className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] bg-[#252525] hover:bg-[#303030] border border-[#3a3a3a] rounded text-[#aaa] hover:text-white"
              >
                Default (ArchIDE/workspace)
              </button>
            </div>

            {/* Drive pills */}
            {drives.length > 0 && (
              <div className="flex items-center gap-1">
                <HardDrive className="w-3 h-3 text-[#666]" />
                {drives.map((d) => (
                  <button
                    key={d}
                    onClick={() => fetchDirectoryList(d)}
                    className="px-1.5 py-0.5 text-[10px] font-mono bg-[#222] hover:bg-[#303030] border border-[#333] rounded text-[#aaa]"
                  >
                    {d.replace(/\/$/, '')}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Directory Listing */}
        <div className="flex items-center justify-between px-3 py-1.5 bg-[#1b1b1b] border-b border-[#262626] text-[11px] text-[#888]">
          <div className="flex items-center gap-1.5 min-w-0">
            <button
              onClick={() => parentPath && fetchDirectoryList(parentPath)}
              disabled={!parentPath || loadingList}
              className="p-1 rounded hover:bg-[#2a2a2a] disabled:opacity-30 text-[#ccc]"
              title="Parent directory"
            >
              <ArrowUp className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono truncate text-[#bbb]" title={browsePath}>
              {browsePath || '...'}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0 text-[10px]">
            {stats.hasToml && (
              <span className="px-1.5 py-0.5 rounded bg-[#163022] text-[#4ade80] border border-[#235238]">
                archide.toml
              </span>
            )}
            <span>{stats.pyCount} .py</span>
            <span>{stats.archCount} .arch</span>
          </div>
        </div>

        <div className="h-60 overflow-y-auto p-2 space-y-0.5 bg-[#141414]">
          {loadingList ? (
            <div className="flex items-center justify-center h-full text-[12px] text-[#777] gap-2">
              <RefreshCw className="w-3.5 h-3.5 animate-spin" /> Loading folders…
            </div>
          ) : dirs.length === 0 ? (
            <div className="flex items-center justify-center h-full text-[11.5px] text-[#666] italic">
              No subdirectories here. Click &ldquo;Load Workspace&rdquo; to open this folder.
            </div>
          ) : (
            dirs.map((d) => (
              <button
                key={d.path}
                onClick={() => setInputPath(d.path)}
                onDoubleClick={() => fetchDirectoryList(d.path)}
                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded text-left text-[12px] transition-colors ${
                  inputPath === d.path
                    ? 'bg-[#233245] text-white border border-[#2d8cf0]/50'
                    : 'text-[#ccc] hover:bg-[#202020] border border-transparent'
                }`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <FolderIcon className="w-3.5 h-3.5 text-[#d4af37] shrink-0" />
                  <span className="truncate">{d.name}</span>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  {d.has_toml && (
                    <span className="flex items-center gap-1 text-[10px] text-[#4ade80] bg-[#142a1e] px-1.5 py-px rounded">
                      <FileCode2 className="w-2.5 h-2.5" />
                      ArchIDE
                    </span>
                  )}
                  <span
                    onClick={(e) => {
                      e.stopPropagation();
                      fetchDirectoryList(d.path);
                    }}
                    className="text-[10px] text-[#777] hover:text-[#ddd] px-1.5 py-0.5 rounded hover:bg-[#2d2d2d]"
                  >
                    Open →
                  </span>
                </div>
              </button>
            ))
          )}
        </div>

        {/* Footer */}
        {errorMsg && (
          <div className="px-4 py-1.5 bg-[#311515] border-t border-[#5a2424] text-[11px] text-[#f87171]">
            {errorMsg}
          </div>
        )}
        <div className="flex items-center justify-between px-4 py-2.5 bg-[#1e1e1e] border-t border-[#2e2e2e]">
          <span className="text-[10.5px] text-[#777]">
            Double-click a folder to enter; user .py files stay untouched unless synced.
          </span>
          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-3 py-1.5 text-[11.5px] text-[#aaa] hover:text-white rounded hover:bg-[#2a2a2a]"
            >
              Cancel
            </button>
            <button
              onClick={handleConfirm}
              disabled={submitting || !inputPath.trim()}
              className="flex items-center gap-1.5 px-3.5 py-1.5 text-[11.5px] font-medium bg-[#2d8cf0] hover:bg-[#3b9cff] disabled:opacity-50 text-white rounded"
            >
              <Check className="w-3.5 h-3.5" />
              {submitting ? 'Loading…' : 'Load Workspace'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
