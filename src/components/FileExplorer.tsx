"use client";

/**
 * src/components/FileExplorer.tsx
 *
 * Logical Workspace Explorer for ArchIDE.
 * Features:
 * - Mirrors the user's real repository directory structure alongside `graphs/` and `archide.toml`
 * - Clear link/protection badges (`🔒` protected reference vs `⚡` live sync)
 * - 1-click toggle between protected & live-synced links, unlink, and link-to-.py actions
 * - Jump directly between linked `.py` <-> `.arch` files
 */

import React, { useState, useRef, useEffect } from 'react';
import { useReactFlow } from '@xyflow/react';
import { useVFSStore } from '../lib/store';
import type { ArchLink, GraphFile } from '../lib/types';
import { getVFSFilePath } from '../lib/utils';
import { normalizeRelPath, stripGraphsPrefix } from '../lib/tomlConfig';
import {
  ChevronDown,
  ChevronRight,
  Folder as FolderIcon,
  FolderOpen,
  FolderPlus,
  FilePlus,
  FolderMinus,
  Edit2,
  Trash2,
  FileCode,
  Network,
  Download,
  Upload,
  Lock,
  Zap,
  Link2,
  Unlink,
  Star,
  Settings2,
} from 'lucide-react';

interface CreatingState {
  type: 'file' | 'folder';
  parentId: string | null;
}

interface RenamingState {
  id: string;
  isFolder: boolean;
  initialName: string;
}

export function FileExplorer() {
  const {
    folders,
    files,
    activeFileId,
    config,
    createFile,
    createFolder,
    renameFile,
    renameFolder,
    deleteFile,
    deleteFolder,
    toggleFolder,
    setAllFoldersExpanded,
    openTab,
    switchFile,
    updateFileState,
    exportProjectJson,
    importProjectJson,
    entryFileId,
    graphsFolderId,
    setEntryGraph,
    toggleLinkSync,
    removeLink,
    linkGraphToPython,
  } = useVFSStore();

  const { getNodes, getEdges } = useReactFlow();

  const getRootFolderId = (folderId: string | null): string | null => {
    if (!folderId) return null;
    let current = folders.find((f) => f.id === folderId);
    while (current && current.parentId) {
      current = folders.find((f) => f.id === current!.parentId);
    }
    return current?.id ?? null;
  };

  const isInGraphsFolder = (folderId: string | null) => getRootFolderId(folderId) === graphsFolderId;

  const [creating, setCreating] = useState<CreatingState | null>(null);
  const [newItemName, setNewItemName] = useState('');
  const [renaming, setRenaming] = useState<RenamingState | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const [linkingFileId, setLinkingFileId] = useState<string | null>(null);
  const [linkTargetPath, setLinkTargetPath] = useState('');

  const inputRef = useRef<HTMLInputElement>(null);
  const renameInputRef = useRef<HTMLInputElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const visibleFiles = files.filter((f) => !f.isPreview);

  const findLinkForFile = (file: GraphFile): { link: ArchLink; isSubgraph: boolean } | null => {
    const rel = normalizeRelPath(getVFSFilePath(file, folders));
    for (const l of config.links) {
      if (file.name.endsWith('.py') && normalizeRelPath(l.python) === rel) {
        return { link: l, isSubgraph: false };
      }
      if (file.name.endsWith('.arch')) {
        if (normalizeRelPath(l.arch) === rel) return { link: l, isSubgraph: false };
        if (l.subgraphs.some((s) => normalizeRelPath(s) === rel)) return { link: l, isSubgraph: true };
      }
    }
    return null;
  };

  const findCounterpartFile = (link: ArchLink, fromFile: GraphFile): GraphFile | undefined => {
    const targetRel = fromFile.name.endsWith('.py')
      ? normalizeRelPath(link.arch)
      : normalizeRelPath(link.python);
    return visibleFiles.find((f) => normalizeRelPath(getVFSFilePath(f, folders)) === targetRel);
  };

  const handleExportProject = () => {
    updateFileState(activeFileId, getNodes(), getEdges());
    const jsonStr = exportProjectJson();
    const blob = new Blob([jsonStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'archide_project.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportProject = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const content = e.target?.result as string;
      if (content) {
        const ok = importProjectJson(content);
        if (!ok) alert('Failed to import project: Invalid format.');
      }
    };
    reader.readAsText(file);
    if (event.target) event.target.value = '';
  };

  useEffect(() => {
    if (creating && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [creating]);

  useEffect(() => {
    if (renaming && renameInputRef.current) {
      renameInputRef.current.focus();
      renameInputRef.current.select();
    }
  }, [renaming]);

  const handleSelectFile = (fileId: string) => {
    updateFileState(activeFileId, getNodes(), getEdges());
    openTab(fileId);
  };

  const handleConfirmCreate = () => {
    if (!creating) return;
    let name = newItemName.trim();
    if (name) {
      updateFileState(activeFileId, getNodes(), getEdges());
      if (creating.type === 'file') {
        const isPyFile = name.endsWith('.py');
        if (!isPyFile && isInGraphsFolder(creating.parentId)) {
          name = name.replace(/\.[^/.]+$/, '') + '.arch';
        }
        createFile(name, creating.parentId, isPyFile ? 'code' : 'graph');
      } else {
        createFolder(name, creating.parentId);
      }
    }
    setCreating(null);
    setNewItemName('');
  };

  const handleConfirmRename = () => {
    if (!renaming) return;
    const name = renameValue.trim();
    if (name) {
      if (renaming.isFolder) {
        renameFolder(renaming.id, name);
      } else {
        renameFile(renaming.id, name);
      }
    }
    setRenaming(null);
    setRenameValue('');
  };

  const handleStartLinkGraph = (file: GraphFile) => {
    const rel = normalizeRelPath(getVFSFilePath(file, folders));
    const stem = stripGraphsPrefix(rel, config.graphsDir);
    setLinkingFileId(file.id);
    setLinkTargetPath(`${stem}.py`);
  };

  const handleConfirmLinkGraph = (fileId: string) => {
    const target = linkTargetPath.trim();
    if (target) {
      linkGraphToPython(fileId, target, true);
    }
    setLinkingFileId(null);
    setLinkTargetPath('');
  };

  const renderTree = (parentId: string | null = null, depth = 0) => {
    const currentFolders = folders.filter((f) => f.parentId === parentId);
    const currentFiles = visibleFiles.filter((f) => (f.parentId ?? null) === parentId);

    return (
      <div className="flex flex-col">
        {/* Folders */}
        {currentFolders.map((folder) => {
          const isRenamingThis = renaming?.id === folder.id && renaming.isFolder;
          const isGraphsRoot = folder.id === graphsFolderId;

          return (
            <div key={folder.id} className="flex flex-col">
              <div
                onClick={() => toggleFolder(folder.id)}
                className="group relative flex items-center justify-between py-1 px-2 cursor-pointer hover:bg-[#232323] rounded-[3px] text-[11.5px] text-[#cccccc] transition-colors"
                style={{ paddingLeft: `${depth * 12 + 6}px` }}
              >
                <div className="flex items-center gap-1.5 min-w-0 flex-1">
                  <span className="text-[#777] hover:text-[#e0e0e0] flex-shrink-0">
                    {folder.isExpanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  </span>
                  <span className={isGraphsRoot ? 'text-[#38bdf8] flex-shrink-0' : 'text-[#d4af37] flex-shrink-0'}>
                    {folder.isExpanded ? <FolderOpen className="w-3.5 h-3.5" /> : <FolderIcon className="w-3.5 h-3.5" />}
                  </span>

                  {isRenamingThis ? (
                    <input
                      ref={renameInputRef}
                      value={renameValue}
                      onChange={(e) => setRenameValue(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') handleConfirmRename();
                        if (e.key === 'Escape') setRenaming(null);
                      }}
                      onBlur={handleConfirmRename}
                      onClick={(e) => e.stopPropagation()}
                      className="bg-[#141414] border border-[#2d8cf0] rounded px-1 text-[11px] text-[#e2e2e2] outline-none w-full"
                    />
                  ) : (
                    <span className="truncate font-medium text-[#d8d8d8]">{folder.name}</span>
                  )}
                </div>

                {!isRenamingThis && (
                  <div className="opacity-0 group-hover:opacity-100 flex items-center gap-0.5 text-[#777] transition-opacity ml-1">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        if (!folder.isExpanded) toggleFolder(folder.id);
                        setCreating({ type: 'file', parentId: folder.id });
                        setNewItemName('');
                      }}
                      title="New File Inside"
                      className="p-0.5 rounded hover:bg-[#333333] hover:text-[#e2e2e2]"
                    >
                      <FilePlus className="w-3 h-3" />
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        if (!folder.isExpanded) toggleFolder(folder.id);
                        setCreating({ type: 'folder', parentId: folder.id });
                        setNewItemName('');
                      }}
                      title="New Subfolder"
                      className="p-0.5 rounded hover:bg-[#333333] hover:text-[#e2e2e2]"
                    >
                      <FolderPlus className="w-3 h-3" />
                    </button>
                    {!isGraphsRoot && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setRenaming({ id: folder.id, isFolder: true, initialName: folder.name });
                          setRenameValue(folder.name);
                        }}
                        title="Rename"
                        className="p-0.5 rounded hover:bg-[#333333] hover:text-[#e2e2e2]"
                      >
                        <Edit2 className="w-3 h-3" />
                      </button>
                    )}
                    {!isGraphsRoot && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          if (confirm(`Delete folder "${folder.name}" and all its contents?`)) {
                            deleteFolder(folder.id);
                          }
                        }}
                        title="Delete Folder"
                        className="hover:text-[#e54545] p-0.5 rounded hover:bg-[#333333]"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                )}
              </div>

              {folder.isExpanded && (
                <div className="flex flex-col">
                  {creating && creating.parentId === folder.id && (
                    <div
                      className="flex items-center gap-1.5 py-1 px-2"
                      style={{ paddingLeft: `${(depth + 1) * 12 + 6}px` }}
                    >
                      {creating.type === 'folder' ? (
                        <FolderIcon className="w-3.5 h-3.5 text-[#d4af37]" />
                      ) : (
                        <FileCode className="w-3.5 h-3.5 text-[#2d8cf0]" />
                      )}
                      <input
                        ref={inputRef}
                        type="text"
                        placeholder={creating.type === 'folder' ? 'folder_name' : 'file_name'}
                        value={newItemName}
                        onChange={(e) => setNewItemName(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') handleConfirmCreate();
                          if (e.key === 'Escape') setCreating(null);
                        }}
                        onBlur={handleConfirmCreate}
                        className="bg-[#141414] border border-[#2d8cf0] rounded px-1.5 py-0.5 text-[11px] text-[#e2e2e2] outline-none flex-1 min-w-0"
                      />
                    </div>
                  )}
                  {renderTree(folder.id, depth + 1)}
                </div>
              )}
            </div>
          );
        })}

        {/* Files */}
        {currentFiles.map((file) => {
          const isActive = file.id === activeFileId;
          const isRenamingThis = renaming?.id === file.id && !renaming.isFolder;
          const isToml = file.name === 'archide.toml' && (file.parentId ?? null) === null;
          const isGraph = file.fileType !== 'code' && file.name.endsWith('.arch');
          const linkInfo = findLinkForFile(file);
          const counterpart = linkInfo ? findCounterpartFile(linkInfo.link, file) : undefined;

          return (
            <div key={file.id} className="flex flex-col">
              <div
                onClick={() => handleSelectFile(file.id)}
                className={`group relative flex items-center justify-between py-1 px-2 cursor-pointer rounded-[3px] text-[11.5px] transition-colors ${
                  isActive
                    ? 'bg-[#2b2b2b] text-[#ffffff] font-medium'
                    : 'text-[#9c9c9c] hover:bg-[#232323] hover:text-[#e0e0e0]'
                }`}
                style={{ paddingLeft: `${depth * 12 + (parentId ? 18 : 8)}px` }}
              >
                <div className="flex items-center gap-1.5 min-w-0 flex-1">
                  {isToml ? (
                    <Settings2 className={`w-3.5 h-3.5 flex-shrink-0 ${isActive ? 'text-[#4ade80]' : 'text-[#6c9]'}`} />
                  ) : isGraph ? (
                    <Network className={`w-3.5 h-3.5 flex-shrink-0 ${isActive ? 'text-[#38bdf8]' : 'text-[#666666]'}`} />
                  ) : (
                    <FileCode className={`w-3.5 h-3.5 flex-shrink-0 ${isActive ? 'text-[#eab308]' : 'text-[#888888]'}`} />
                  )}

                  {isRenamingThis ? (
                    <input
                      ref={renameInputRef}
                      value={renameValue}
                      onChange={(e) => setRenameValue(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') handleConfirmRename();
                        if (e.key === 'Escape') setRenaming(null);
                      }}
                      onBlur={handleConfirmRename}
                      onClick={(e) => e.stopPropagation()}
                      className="bg-[#141414] border border-[#2d8cf0] rounded px-1 text-[11px] text-[#e2e2e2] outline-none w-full"
                    />
                  ) : (
                    <div className="flex items-center gap-1.5 min-w-0 flex-1">
                      <span className="truncate">{file.name}</span>
                      {isToml && (
                        <span className="text-[9px] text-[#4ade80] border border-[#4ade80]/30 bg-[#4ade80]/10 px-1 rounded shrink-0">
                          Config
                        </span>
                      )}
                      {isGraph && file.id === entryFileId && (
                        <span className="text-[9px] text-[#eab308] border border-[#eab308]/30 bg-[#eab308]/10 px-1 rounded shrink-0">
                          Main
                        </span>
                      )}
                      {linkInfo && (
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            if (counterpart) switchFile(counterpart.id);
                          }}
                          title={
                            linkInfo.link.sync
                              ? `Live Synced ↔ ${file.name.endsWith('.py') ? linkInfo.link.arch : linkInfo.link.python} (click to open)`
                              : `Protected Reference ↔ ${file.name.endsWith('.py') ? linkInfo.link.arch : linkInfo.link.python} (click to open)`
                          }
                          className={`flex items-center gap-0.5 text-[9px] px-1 rounded border shrink-0 transition-colors ${
                            linkInfo.link.sync
                              ? 'text-[#38bdf8] border-[#38bdf8]/40 bg-[#38bdf8]/10 hover:bg-[#38bdf8]/20'
                              : 'text-[#fbbf24] border-[#fbbf24]/30 bg-[#fbbf24]/10 hover:bg-[#fbbf24]/20'
                          }`}
                        >
                          {linkInfo.link.sync ? <Zap className="w-2.5 h-2.5" /> : <Lock className="w-2.5 h-2.5" />}
                        </button>
                      )}
                    </div>
                  )}
                </div>

                {/* Hover actions on file */}
                {!isRenamingThis && (
                  <div className="opacity-0 group-hover:opacity-100 flex items-center gap-0.5 text-[#777] transition-opacity ml-1 shrink-0">
                    {isGraph && file.id !== entryFileId && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setEntryGraph(file.id);
                        }}
                        title="Set as Main Entry Graph"
                        className="p-0.5 rounded hover:bg-[#3a3a3a] hover:text-[#eab308]"
                      >
                        <Star className="w-3 h-3" />
                      </button>
                    )}

                    {linkInfo && !linkInfo.isSubgraph && (
                      <>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleLinkSync(linkInfo.link.id);
                          }}
                          title={
                            linkInfo.link.sync
                              ? 'Switch to Protected (Compile will not overwrite .py)'
                              : 'Enable Live Sync (Compile + Save will update .py)'
                          }
                          className="p-0.5 rounded hover:bg-[#3a3a3a] hover:text-[#38bdf8]"
                        >
                          {linkInfo.link.sync ? <Lock className="w-3 h-3" /> : <Zap className="w-3 h-3" />}
                        </button>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            removeLink(linkInfo.link.id);
                          }}
                          title="Unlink (.py and .arch stay independent)"
                          className="p-0.5 rounded hover:bg-[#3a3a3a] hover:text-[#f87171]"
                        >
                          <Unlink className="w-3 h-3" />
                        </button>
                      </>
                    )}

                    {isGraph && !linkInfo && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleStartLinkGraph(file);
                        }}
                        title="Link graph to a .py file"
                        className="p-0.5 rounded hover:bg-[#3a3a3a] hover:text-[#38bdf8]"
                      >
                        <Link2 className="w-3 h-3" />
                      </button>
                    )}

                    {!isToml && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setRenaming({ id: file.id, isFolder: false, initialName: file.name });
                          setRenameValue(file.name);
                        }}
                        title="Rename File"
                        className="p-0.5 rounded hover:bg-[#3a3a3a] hover:text-[#e2e2e2]"
                      >
                        <Edit2 className="w-3 h-3" />
                      </button>
                    )}

                    {!isToml && visibleFiles.length > 1 && file.id !== entryFileId && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          if (confirm(`Remove "${file.name}" from workspace?`)) {
                            deleteFile(file.id);
                          }
                        }}
                        title="Delete File"
                        className="hover:text-[#e54545] p-0.5 rounded hover:bg-[#3a3a3a]"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                )}
              </div>

              {/* Inline link target prompt for unlinked .arch */}
              {linkingFileId === file.id && (
                <div
                  className="flex items-center gap-1 py-1 px-2 bg-[#141414]"
                  style={{ paddingLeft: `${depth * 12 + 22}px` }}
                >
                  <input
                    autoFocus
                    value={linkTargetPath}
                    onChange={(e) => setLinkTargetPath(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleConfirmLinkGraph(file.id);
                      if (e.key === 'Escape') setLinkingFileId(null);
                    }}
                    placeholder="e.g. models/net.py"
                    className="bg-[#1b1b1b] border border-[#2d8cf0] rounded px-1.5 py-0.5 text-[10.5px] font-mono text-[#e2e2e2] outline-none flex-1 min-w-0"
                  />
                  <button
                    onClick={() => handleConfirmLinkGraph(file.id)}
                    className="text-[10px] px-1.5 py-0.5 bg-[#2d8cf0] text-white rounded"
                  >
                    Link
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <aside
      className="flex flex-col flex-shrink-0 overflow-hidden select-none"
      style={{
        width: 240,
        background: '#191919',
        borderRight: '1px solid #282828',
      }}
    >
      {/* Explorer Header */}
      <div
        className="flex items-center justify-between px-3 flex-shrink-0"
        style={{ height: 34, borderBottom: '1px solid #282828' }}
      >
        <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#888888] truncate">
          {config.projectName || 'Explorer'}
        </span>

        <div className="flex items-center gap-0.5 text-[#777]">
          <button
            onClick={() => {
              setCreating({ type: 'file', parentId: null });
              setNewItemName('');
            }}
            title="New File"
            className="p-1 hover:text-[#e2e2e2] hover:bg-[#252525] rounded transition-colors"
          >
            <FilePlus className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => {
              setCreating({ type: 'folder', parentId: null });
              setNewItemName('');
            }}
            title="New Folder"
            className="p-1 hover:text-[#e2e2e2] hover:bg-[#252525] rounded transition-colors"
          >
            <FolderPlus className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setAllFoldersExpanded(false)}
            title="Collapse All Folders"
            className="p-1 hover:text-[#e2e2e2] hover:bg-[#252525] rounded transition-colors"
          >
            <FolderMinus className="w-3.5 h-3.5" />
          </button>
          <div className="w-[1px] h-3 bg-[#333] mx-0.5" />
          <button
            onClick={handleExportProject}
            title="Export Project JSON"
            className="p-1 hover:text-[#e2e2e2] hover:bg-[#252525] rounded transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => fileInputRef.current?.click()}
            title="Import Project JSON"
            className="p-1 hover:text-[#e2e2e2] hover:bg-[#252525] rounded transition-colors"
          >
            <Upload className="w-3.5 h-3.5" />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json"
            onChange={handleImportProject}
            className="hidden"
          />
        </div>
      </div>

      {/* Directory & File Tree View */}
      <div className="flex-1 overflow-y-auto p-1.5 space-y-0.5">
        {creating && creating.parentId === null && (
          <div className="flex items-center gap-1.5 py-1 px-2">
            {creating.type === 'folder' ? (
              <FolderIcon className="w-3.5 h-3.5 text-[#d4af37]" />
            ) : (
              <FileCode className="w-3.5 h-3.5 text-[#2d8cf0]" />
            )}
            <input
              ref={inputRef}
              type="text"
              placeholder={creating.type === 'folder' ? 'folder_name' : 'file_name'}
              value={newItemName}
              onChange={(e) => setNewItemName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleConfirmCreate();
                if (e.key === 'Escape') setCreating(null);
              }}
              onBlur={handleConfirmCreate}
              className="bg-[#141414] border border-[#2d8cf0] rounded px-1.5 py-0.5 text-[11px] text-[#e2e2e2] outline-none flex-1 min-w-0"
            />
          </div>
        )}

        {renderTree(null, 0)}
      </div>
    </aside>
  );
}
