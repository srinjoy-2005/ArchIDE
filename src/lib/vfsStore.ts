import { create } from 'zustand';
import { Node, Edge } from '@xyflow/react';
import {
  Folder,
  GraphFile,
  ArchIDEProject,
  ArchVariable,
  ArchVariableType,
  ArchVariableScope,
  ArchConfig,
  ArchLink,
} from './types';
import {
  createDefaultConfig,
  normalizeRelPath,
  parseArchideToml,
  serializeArchideToml,
  serverConfigToArchConfig,
  stripGraphsPrefix,
} from './tomlConfig';
import { getVFSFilePath } from './utils';

const generateId = () => Math.random().toString(36).substring(2, 9);

function getOrCreateFolderPath(
  folders: Folder[],
  parentId: string | null,
  pathParts: string[]
): string | null {
  if (pathParts.length === 0) return parentId;
  const part = pathParts[0];
  let folder = folders.find((f) => f.parentId === parentId && f.name === part);
  if (!folder) {
    folder = { id: generateId(), name: part, parentId, isExpanded: true };
    folders.push(folder);
  }
  return getOrCreateFolderPath(folders, folder.id, pathParts.slice(1));
}

function migrateParameters(raw: any[]): ArchVariable[] {
  return raw.map((p) => ({
    id: generateId(),
    name: p.name ?? 'unnamed',
    type: (p.type as ArchVariableType) ?? 'int',
    default: p.default ?? 0,
    description: p.description ?? '',
    scope: (p.scope as ArchVariableScope) ?? 'init_param',
  }));
}

function buildConfigTomlFile(files: GraphFile[], nextConfig: ArchConfig): GraphFile[] {
  const tomlText = serializeArchideToml(nextConfig);
  const existingIdx = files.findIndex((f) => f.name === 'archide.toml' && (f.parentId ?? null) === null);
  if (existingIdx >= 0) {
    const updated = [...files];
    updated[existingIdx] = { ...updated[existingIdx], compiledCode: tomlText };
    return updated;
  }
  return [
    {
      id: 'archide_toml',
      name: 'archide.toml',
      parentId: null,
      nodes: [],
      edges: [],
      fileType: 'code',
      compiledCode: tomlText,
    },
    ...files,
  ];
}

function resolveEntryFileId(files: GraphFile[], folders: Folder[], entryGraph: string): string {
  const normEntry = normalizeRelPath(entryGraph);
  const byExactPath = files.find(
    (f) => !f.isPreview && f.fileType !== 'code' && normalizeRelPath(getVFSFilePath(f, folders)) === normEntry
  );
  if (byExactPath) return byExactPath.id;
  const fallback =
    files.find((f) => !f.isPreview && f.name === 'main.arch') ||
    files.find((f) => !f.isPreview && f.fileType !== 'code' && f.name.endsWith('.arch')) ||
    files[0];
  return fallback?.id || 'main';
}

const initialConfig = createDefaultConfig('workspace');

interface VFSState {
  folders: Folder[];
  files: GraphFile[];
  openTabIds: string[];
  activeFileId: string;
  entryFileId: string;
  /** True when auto-save is active: every node/edge change is persisted to backend */
  isSaving: boolean;
  /** Stable UID for the root graphs/ folder — unaffected by user renames */
  graphsFolderId: string;
  /** Active workspace directory path on disk (default: 'workspace') */
  workspacePath: string;
  /** Parsed archide.toml configuration */
  config: ArchConfig;
  /** Latest virtual compiled preview tab ID, if any */
  lastCompiledFileId: string | null;

  setWorkspacePath: (path: string) => void;
  setEntryFileId: (id: string) => void;
  setEntryGraph: (archFileId: string) => void;
  setIsSaving: (val: boolean) => void;

  handleCompiledFiles: (
    compiledData: Record<string, string>,
    linkedFiles?: Record<string, string>,
    targetGraphId?: string
  ) => void;
  applyDecompiledGraphs: (
    relPyPath: string | null,
    primaryGraphKey: string,
    graphsMap: Record<string, any>
  ) => string | null;
  overwriteFilesFromVFS: (filesMap: Record<string, any>) => void;
  restoreVFSFromFiles: (
    filesMap: Record<string, any>,
    rootPath?: string,
    serverConfig?: any
  ) => void;

  toggleLinkSync: (linkId: string) => void;
  removeLink: (linkId: string) => void;
  linkGraphToPython: (archFileId: string, targetPyRelPath: string, sync?: boolean, initialCode?: string) => void;

  openTab: (id: string) => void;
  closeTab: (id: string) => void;
  switchFile: (id: string) => void;
  updateFileState: (id: string, nodes: Node[], edges: Edge[]) => void;
  updateFileCode: (id: string, code: string) => void;

  createFolder: (name: string, parentId?: string | null) => void;
  renameFolder: (id: string, newName: string) => void;
  deleteFolder: (id: string) => void;
  toggleFolder: (id: string) => void;
  setAllFoldersExpanded: (expanded: boolean) => void;

  createFile: (name: string, parentId?: string | null, fileType?: 'graph' | 'code') => void;
  renameFile: (id: string, newName: string) => void;
  deleteFile: (id: string) => void;
  moveItem: (id: string, isFolder: boolean, targetParentId: string | null) => void;

  exportProjectJson: () => string;
  importProjectJson: (jsonStr: string) => boolean;

  // Variable management (per active file)
  addVariable: (fileId: string, variable: Omit<ArchVariable, 'id'>) => void;
  updateVariable: (fileId: string, varId: string, updates: Partial<ArchVariable>) => void;
  deleteVariable: (fileId: string, varId: string) => void;
  /** Clears all @var:<varName> bindings from node paramValues in the given file */
  clearVariableBindings: (fileId: string, varName: string) => void;
}

export const useVFSStore = create<VFSState>((set, get) => ({
  folders: [
    { id: 'fol_graphs', name: 'graphs', parentId: null, isExpanded: true },
  ],
  files: [
    {
      id: 'archide_toml',
      name: 'archide.toml',
      parentId: null,
      nodes: [],
      edges: [],
      fileType: 'code',
      compiledCode: serializeArchideToml(initialConfig),
    },
    {
      id: 'main',
      name: 'main.arch',
      parentId: 'fol_graphs',
      nodes: [],
      edges: [],
      fileType: 'graph',
    },
  ],
  openTabIds: ['main'],
  activeFileId: 'main',
  entryFileId: 'main',
  isSaving: typeof window !== 'undefined' && sessionStorage.getItem('archide_session_disk_sync') === 'true',
  graphsFolderId: 'fol_graphs',
  workspacePath:
    (typeof window !== 'undefined' && sessionStorage.getItem('archide_workspace_path')) || 'workspace',
  config: initialConfig,
  lastCompiledFileId: null,

  setWorkspacePath: (path) => {
    if (typeof window !== 'undefined') {
      sessionStorage.setItem('archide_workspace_path', path);
    }
    set({ workspacePath: path });
  },

  setEntryFileId: (id) => set({ entryFileId: id }),

  setEntryGraph: (archFileId) =>
    set((state) => {
      const target = state.files.find((f) => f.id === archFileId);
      if (!target || target.fileType === 'code') return state;
      const relPath = normalizeRelPath(getVFSFilePath(target, state.folders));
      const nextConfig: ArchConfig = { ...state.config, entryGraph: relPath };
      return {
        entryFileId: archFileId,
        config: nextConfig,
        files: buildConfigTomlFile(state.files, nextConfig),
      };
    }),

  setIsSaving: (val) => {
    if (typeof window !== 'undefined') {
      if (val) {
        sessionStorage.setItem('archide_session_disk_sync', 'true');
      } else {
        sessionStorage.removeItem('archide_session_disk_sync');
      }
    }
    set({ isSaving: val });
  },

  handleCompiledFiles: (compiledData, linkedFiles = {}, targetGraphId) => {
    set((state) => {
      let newFiles = [...state.files];
      const newFolders = [...state.folders];
      const newOpenTabIds = [...state.openTabIds];
      const graphsDir = state.config.graphsDir || 'graphs';
      let lastCompiledFileId: string | null = null;

      // 1. Update ONLY linked .py files where sync === true
      for (const link of state.config.links) {
        if (!link.sync) continue;
        const pyRel = normalizeRelPath(link.python);
        const code = linkedFiles[pyRel];
        if (code === undefined) continue;

        const parts = pyRel.split('/');
        const fileName = parts.pop() || 'model.py';
        const parentId = getOrCreateFolderPath(newFolders, null, parts);

        const existingIdx = newFiles.findIndex(
          (f) => !f.isPreview && f.parentId === parentId && f.name === fileName
        );
        if (existingIdx >= 0) {
          newFiles[existingIdx] = {
            ...newFiles[existingIdx],
            compiledCode: code,
            isGenerated: true,
          };
          lastCompiledFileId = newFiles[existingIdx].id;
        } else {
          const newId = generateId();
          newFiles.push({
            id: newId,
            name: fileName,
            parentId,
            nodes: [],
            edges: [],
            fileType: 'code',
            compiledCode: code,
            isGenerated: true,
          });
          lastCompiledFileId = newId;
        }
      }

      // 2. For the target graph: if it is unlinked or protected (sync === false), provide an in-memory preview tab
      const targetKey = targetGraphId ? normalizeRelPath(targetGraphId) : Object.keys(compiledData)[0];
      if (targetKey) {
        const matchingLink = state.config.links.find(
          (l) => stripGraphsPrefix(l.arch, graphsDir) === targetKey
        );

        if (!matchingLink || !matchingLink.sync) {
          const previewCode =
            (matchingLink && linkedFiles[normalizeRelPath(matchingLink.python)]) ||
            compiledData[targetKey] ||
            Object.values(compiledData)[0] ||
            '';

          if (previewCode) {
            const previewId = `preview:${targetKey}`;
            const baseName = targetKey.split('/').pop() || 'model';
            const previewName = `${baseName}.preview.py`;
            const existingIdx = newFiles.findIndex((f) => f.id === previewId);

            if (existingIdx >= 0) {
              newFiles[existingIdx] = {
                ...newFiles[existingIdx],
                name: previewName,
                compiledCode: previewCode,
                isPreview: true,
                previewForGraphId: targetKey,
              };
            } else {
              newFiles.push({
                id: previewId,
                name: previewName,
                parentId: null,
                nodes: [],
                edges: [],
                fileType: 'code',
                compiledCode: previewCode,
                isPreview: true,
                previewForGraphId: targetKey,
              });
            }

            if (!newOpenTabIds.includes(previewId)) {
              newOpenTabIds.push(previewId);
            }
            lastCompiledFileId = previewId;
          }
        }
      }

      return {
        files: newFiles,
        folders: newFolders,
        openTabIds: newOpenTabIds,
        lastCompiledFileId,
      };
    });
  },

  applyDecompiledGraphs: (relPyPath, primaryGraphKey, graphsMap) => {
    let primaryFileId: string | null = null;
    set((state) => {
      let newFiles = [...state.files];
      const newFolders = [...state.folders];
      const graphsFolderId = state.graphsFolderId;
      const graphsDir = state.config.graphsDir || 'graphs';

      if (!newFolders.find((f) => f.id === graphsFolderId)) {
        newFolders.unshift({ id: graphsFolderId, name: graphsDir, parentId: null, isExpanded: true });
      }

      for (const [graphKey, content] of Object.entries(graphsMap)) {
        const cleanKey = normalizeRelPath(graphKey);
        const parts = cleanKey.split('/');
        const baseName = parts.pop() || 'main';
        const fileName = baseName.endsWith('.arch') ? baseName : `${baseName}.arch`;
        const targetParentId = getOrCreateFolderPath(newFolders, graphsFolderId, parts);

        const rawVars: any[] = content.variables ?? content.parameters ?? [];
        const variables: ArchVariable[] = migrateParameters(rawVars);

        const existingIdx = newFiles.findIndex(
          (f) => !f.isPreview && f.name === fileName && f.parentId === targetParentId
        );
        let fileId: string;
        if (existingIdx >= 0) {
          fileId = newFiles[existingIdx].id;
          newFiles[existingIdx] = {
            ...newFiles[existingIdx],
            nodes: content.nodes || [],
            edges: (content.edges || []).map((e: any) => ({ ...e, type: 'tensor' })),
            variables,
          };
        } else {
          fileId = cleanKey === 'main' && !newFiles.some((f) => f.id === 'main') ? 'main' : generateId();
          newFiles.push({
            id: fileId,
            name: fileName,
            parentId: targetParentId,
            nodes: content.nodes || [],
            edges: (content.edges || []).map((e: any) => ({ ...e, type: 'tensor' })),
            variables,
            fileType: 'graph',
          });
        }

        if (cleanKey === normalizeRelPath(primaryGraphKey)) {
          primaryFileId = fileId;
        }
      }

      // Upsert [[links]] in archide.toml (sync = false by default on decompile, preserving existing sync if already linked)
      let nextConfig = state.config;
      if (relPyPath) {
        const normPy = normalizeRelPath(relPyPath);
        const normPrimaryKey = normalizeRelPath(primaryGraphKey);
        const primaryArchPath = `${graphsDir}/${normPrimaryKey}.arch`;
        const subgraphs = Object.keys(graphsMap)
          .map((k) => normalizeRelPath(k))
          .filter((k) => k !== normPrimaryKey)
          .map((k) => `${graphsDir}/${k}.arch`);

        const existingIdx = state.config.links.findIndex(
          (l) => normalizeRelPath(l.python) === normPy || normalizeRelPath(l.arch) === primaryArchPath
        );
        const nextLinks = [...state.config.links];
        if (existingIdx >= 0) {
          nextLinks[existingIdx] = {
            ...nextLinks[existingIdx],
            python: normPy,
            arch: primaryArchPath,
            subgraphs,
          };
        } else {
          const slug = normPrimaryKey.replace(/[^A-Za-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'graph';
          nextLinks.push({
            id: `link_${slug}_${generateId().slice(0, 4)}`,
            python: normPy,
            arch: primaryArchPath,
            subgraphs,
            sync: false,
          });
        }
        nextConfig = { ...state.config, links: nextLinks };
        newFiles = buildConfigTomlFile(newFiles, nextConfig);
      }

      return { files: newFiles, folders: newFolders, config: nextConfig };
    });
    return primaryFileId;
  },

  overwriteFilesFromVFS: (filesMap) =>
    set((state) => {
      const newFiles = [...state.files];
      const newFolders = [...state.folders];
      const graphsFolderId = state.graphsFolderId;
      if (!newFolders.find((f) => f.id === graphsFolderId)) return state;

      for (const [fileId, content] of Object.entries(filesMap)) {
        const parts = normalizeRelPath(fileId).split('/');
        const fileName = (parts.pop() || 'main') + '.arch';
        const targetParentId = getOrCreateFolderPath(newFolders, graphsFolderId, parts);

        const rawVars: any[] = content.variables ?? content.parameters ?? [];
        const variables: ArchVariable[] = migrateParameters(rawVars);

        const existingIdx = newFiles.findIndex(
          (f) => f.name === fileName && f.parentId === targetParentId
        );
        if (existingIdx >= 0) {
          newFiles[existingIdx] = {
            ...newFiles[existingIdx],
            nodes: content.nodes || [],
            edges: (content.edges || []).map((e: any) => ({ ...e, type: 'tensor' })),
            variables,
          };
        } else {
          newFiles.push({
            id: fileId === 'main' ? 'main' : generateId(),
            name: fileName,
            parentId: targetParentId,
            nodes: content.nodes || [],
            edges: (content.edges || []).map((e: any) => ({ ...e, type: 'tensor' })),
            variables,
            fileType: 'graph',
          });
        }
      }
      return { files: newFiles, folders: newFolders };
    }),

  restoreVFSFromFiles: (filesMap, rootPath, serverConfig) =>
    set((state) => {
      const normalizedMap: Record<string, any> = {};
      for (const [k, v] of Object.entries(filesMap || {})) {
        const nk = normalizeRelPath(k);
        if (nk) normalizedMap[nk] = v;
      }

      const fallbackName = rootPath ? rootPath.replace(/\\/g, '/').split('/').filter(Boolean).pop() || 'workspace' : 'workspace';
      let parsedConfig: ArchConfig;
      if (typeof normalizedMap['archide.toml'] === 'string') {
        parsedConfig = parseArchideToml(normalizedMap['archide.toml'], fallbackName);
      } else if (serverConfig) {
        parsedConfig = serverConfigToArchConfig(serverConfig, fallbackName);
      } else {
        parsedConfig = createDefaultConfig(fallbackName);
      }

      const graphsDirName = parsedConfig.graphsDir || 'graphs';
      const graphsPrefix = `${graphsDirName}/`;

      const newFolders: Folder[] = [
        { id: state.graphsFolderId, name: graphsDirName, parentId: null, isExpanded: true },
      ];
      let newFiles: GraphFile[] = [];

      for (const [relPath, content] of Object.entries(normalizedMap)) {
        const parts = relPath.split('/');
        const fileName = parts.pop() || 'file';

        let parentId: string | null = null;
        if (parts.length > 0) {
          if (relPath.startsWith(graphsPrefix)) {
            parentId = getOrCreateFolderPath(newFolders, state.graphsFolderId, parts.slice(1));
          } else {
            parentId = getOrCreateFolderPath(newFolders, null, parts);
          }
        }

        const isGraph =
          fileName.endsWith('.arch') &&
          typeof content === 'object' &&
          content !== null &&
          Array.isArray(content?.nodes);

        if (isGraph) {
          const rawVars: any[] = content?.variables ?? content?.parameters ?? [];
          const variables: ArchVariable[] = migrateParameters(rawVars);
          const fileId = relPath === parsedConfig.entryGraph ? 'main' : generateId();
          newFiles.push({
            id: fileId,
            name: fileName,
            parentId,
            nodes: Array.isArray(content?.nodes) ? content.nodes : [],
            edges: (Array.isArray(content?.edges) ? content.edges : []).map((e: any) => ({
              ...e,
              type: 'tensor',
            })),
            variables,
            fileType: 'graph',
          });
        } else {
          const codeText = typeof content === 'string' ? content : JSON.stringify(content, null, 2);
          newFiles.push({
            id: relPath === 'archide.toml' ? 'archide_toml' : generateId(),
            name: fileName,
            parentId,
            nodes: [],
            edges: [],
            fileType: 'code',
            compiledCode: codeText,
          });
        }
      }

      // Ensure archide.toml is always present in VFS
      if (!newFiles.some((f) => f.name === 'archide.toml' && (f.parentId ?? null) === null)) {
        newFiles = buildConfigTomlFile(newFiles, parsedConfig);
      }

      // Ensure at least one graph file if repo had none yet? Keep empty graphs/ folder if user loaded a pure Python repo
      const entryFileId = resolveEntryFileId(newFiles, newFolders, parsedConfig.entryGraph);
      const firstOpenFile =
        newFiles.find((f) => f.id === entryFileId) ||
        newFiles.find((f) => f.name.endsWith('.py')) ||
        newFiles[0];
      const activeFileId = firstOpenFile?.id || 'main';

      if (rootPath && typeof window !== 'undefined') {
        sessionStorage.setItem('archide_workspace_path', rootPath);
      }

      return {
        folders: newFolders,
        files: newFiles,
        openTabIds: activeFileId ? [activeFileId] : [],
        activeFileId,
        entryFileId,
        config: parsedConfig,
        workspacePath: rootPath || state.workspacePath,
        lastCompiledFileId: null,
      };
    }),

  toggleLinkSync: (linkId) =>
    set((state) => {
      const nextLinks = state.config.links.map((l) =>
        l.id === linkId ? { ...l, sync: !l.sync } : l
      );
      const nextConfig = { ...state.config, links: nextLinks };
      return {
        config: nextConfig,
        files: buildConfigTomlFile(state.files, nextConfig),
      };
    }),

  removeLink: (linkId) =>
    set((state) => {
      const nextLinks = state.config.links.filter((l) => l.id !== linkId);
      const nextConfig = { ...state.config, links: nextLinks };
      return {
        config: nextConfig,
        files: buildConfigTomlFile(state.files, nextConfig),
      };
    }),

  linkGraphToPython: (archFileId, targetPyRelPath, sync = true, initialCode) =>
    set((state) => {
      const archFile = state.files.find((f) => f.id === archFileId);
      if (!archFile) return state;

      const archRel = normalizeRelPath(getVFSFilePath(archFile, state.folders));
      let pyRel = normalizeRelPath(targetPyRelPath);
      if (!pyRel) return state;
      if (!pyRel.endsWith('.py')) pyRel += '.py';

      let newFiles = [...state.files];
      const newFolders = [...state.folders];
      const newOpenTabIds = [...state.openTabIds];

      // Ensure target .py exists in VFS
      const parts = pyRel.split('/');
      const pyName = parts.pop() || 'model.py';
      const pyParentId = getOrCreateFolderPath(newFolders, null, parts);

      const existingPyIdx = newFiles.findIndex(
        (f) => !f.isPreview && f.parentId === pyParentId && f.name === pyName
      );
      let pyFileId: string;
      if (existingPyIdx >= 0) {
        pyFileId = newFiles[existingPyIdx].id;
        if (initialCode !== undefined) {
          newFiles[existingPyIdx] = { ...newFiles[existingPyIdx], compiledCode: initialCode, isGenerated: sync };
        }
      } else {
        pyFileId = generateId();
        newFiles.push({
          id: pyFileId,
          name: pyName,
          parentId: pyParentId,
          nodes: [],
          edges: [],
          fileType: 'code',
          compiledCode: initialCode ?? '# Linked PyTorch module (run Compile to populate)\n',
          isGenerated: sync,
        });
      }

      // Close virtual preview tab for this graph if open
      const graphKey = stripGraphsPrefix(archRel, state.config.graphsDir);
      const previewId = `preview:${graphKey}`;
      newFiles = newFiles.filter((f) => f.id !== previewId);
      const filteredTabs = newOpenTabIds.filter((t) => t !== previewId);

      // Upsert link in archide.toml
      const nextLinks = [...state.config.links];
      const existingLinkIdx = nextLinks.findIndex(
        (l) => normalizeRelPath(l.arch) === archRel || normalizeRelPath(l.python) === pyRel
      );
      if (existingLinkIdx >= 0) {
        nextLinks[existingLinkIdx] = {
          ...nextLinks[existingLinkIdx],
          python: pyRel,
          arch: archRel,
          sync,
        };
      } else {
        const slug = graphKey.replace(/[^A-Za-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'graph';
        nextLinks.push({
          id: `link_${slug}_${generateId().slice(0, 4)}`,
          python: pyRel,
          arch: archRel,
          subgraphs: [],
          sync,
        });
      }

      const nextConfig = { ...state.config, links: nextLinks };
      newFiles = buildConfigTomlFile(newFiles, nextConfig);

      return {
        folders: newFolders,
        files: newFiles,
        config: nextConfig,
        openTabIds: filteredTabs,
        activeFileId: state.activeFileId === previewId ? pyFileId : state.activeFileId,
      };
    }),

  openTab: (id) => {
    set((state) => {
      const fileExists = state.files.some((f) => f.id === id);
      if (!fileExists) return state;
      const alreadyOpen = state.openTabIds.includes(id);
      return {
        openTabIds: alreadyOpen ? state.openTabIds : [...state.openTabIds, id],
        activeFileId: id,
      };
    });
  },

  closeTab: (id) => {
    set((state) => {
      const tabIndex = state.openTabIds.indexOf(id);
      if (tabIndex === -1) return state;

      const closedFile = state.files.find((f) => f.id === id);
      const remainingFiles = closedFile?.isPreview
        ? state.files.filter((f) => f.id !== id)
        : state.files;

      const newOpenTabs = state.openTabIds.filter((tId) => tId !== id);

      if (newOpenTabs.length === 0) {
        const remainingFile = remainingFiles.find((f) => f.id !== id) || remainingFiles[0];
        if (remainingFile) {
          return {
            files: remainingFiles,
            openTabIds: [remainingFile.id],
            activeFileId: remainingFile.id,
          };
        }
        const fallbackId = generateId();
        return {
          files: [{ id: fallbackId, name: 'main.arch', parentId: null, nodes: [], edges: [], fileType: 'graph' }],
          openTabIds: [fallbackId],
          activeFileId: fallbackId,
        };
      }

      let nextActiveId = state.activeFileId;
      if (state.activeFileId === id) {
        const nextIndex = Math.min(tabIndex, newOpenTabs.length - 1);
        nextActiveId = newOpenTabs[nextIndex];
      }

      return {
        files: remainingFiles,
        openTabIds: newOpenTabs,
        activeFileId: nextActiveId,
      };
    });
  },

  switchFile: (id) => {
    set((state) => {
      const targetFile = state.files.find((f) => f.id === id);
      if (!targetFile) return state;
      const alreadyOpen = state.openTabIds.includes(id);
      return {
        openTabIds: alreadyOpen ? state.openTabIds : [...state.openTabIds, id],
        activeFileId: id,
      };
    });
  },

  updateFileState: (id, nodes, edges) => {
    set((state) => ({
      files: state.files.map((f) => (f.id === id ? { ...f, nodes, edges } : f)),
    }));
  },

  updateFileCode: (id, code) => {
    set((state) => {
      const target = state.files.find((f) => f.id === id);
      const updatedFiles = state.files.map((f) =>
        f.id === id ? { ...f, compiledCode: code } : f
      );
      if (target && target.name === 'archide.toml' && (target.parentId ?? null) === null) {
        const nextConfig = parseArchideToml(code, state.config.projectName);
        const nextEntry = resolveEntryFileId(updatedFiles, state.folders, nextConfig.entryGraph);
        return {
          files: updatedFiles,
          config: nextConfig,
          entryFileId: nextEntry,
        };
      }
      return { files: updatedFiles };
    });
  },

  createFolder: (name, parentId = null) => {
    const newFolder: Folder = {
      id: generateId(),
      name: name.trim() || 'New Folder',
      parentId: parentId ?? null,
      isExpanded: true,
    };
    set((state) => ({
      folders: [...state.folders, newFolder],
    }));
  },

  renameFolder: (id, newName) => {
    const trimmed = newName.trim();
    if (!trimmed) return;
    set((state) => ({
      folders: state.folders.map((f) => (f.id === id ? { ...f, name: trimmed } : f)),
    }));
  },

  deleteFolder: (id) => {
    set((state) => {
      const getDescendantFolderIds = (folderId: string): string[] => {
        const children = state.folders.filter((f) => f.parentId === folderId);
        return [folderId, ...children.flatMap((c) => getDescendantFolderIds(c.id))];
      };

      const folderIdsToDelete = new Set(getDescendantFolderIds(id));
      const remainingFolders = state.folders.filter((f) => !folderIdsToDelete.has(f.id));

      const entryFile = state.files.find((f) => f.id === state.entryFileId);
      const isEntryInDeletedFolder =
        entryFile && entryFile.parentId && folderIdsToDelete.has(entryFile.parentId);

      const remainingFiles = state.files.filter(
        (f) => !f.parentId || !folderIdsToDelete.has(f.parentId) || f.id === state.entryFileId
      );

      if (isEntryInDeletedFolder && entryFile) {
        const idx = remainingFiles.findIndex((f) => f.id === entryFile.id);
        if (idx >= 0) {
          remainingFiles[idx] = { ...remainingFiles[idx], parentId: null };
        }
      }

      const remainingDeletedFileIds = new Set(
        state.files
          .filter((f) => f.parentId && folderIdsToDelete.has(f.parentId) && f.id !== state.entryFileId)
          .map((f) => f.id)
      );
      const remainingOpenTabs = state.openTabIds.filter(
        (tabId) => !remainingDeletedFileIds.has(tabId)
      );

      if (remainingFiles.length === 0) {
        const fallbackId = generateId();
        return {
          folders: remainingFolders,
          files: [{ id: fallbackId, name: 'main.arch', parentId: null, nodes: [], edges: [], fileType: 'graph' }],
          openTabIds: [fallbackId],
          activeFileId: fallbackId,
        };
      }

      const activeStillExists = remainingFiles.some((f) => f.id === state.activeFileId);
      const nextActiveId = activeStillExists
        ? state.activeFileId
        : remainingOpenTabs[0] || remainingFiles[0].id;

      return {
        folders: remainingFolders,
        files: remainingFiles,
        openTabIds: remainingOpenTabs.length > 0 ? remainingOpenTabs : [nextActiveId],
        activeFileId: nextActiveId,
      };
    });
  },

  toggleFolder: (id) => {
    set((state) => ({
      folders: state.folders.map((f) =>
        f.id === id ? { ...f, isExpanded: !f.isExpanded } : f
      ),
    }));
  },

  setAllFoldersExpanded: (expanded) => {
    set((state) => ({
      folders: state.folders.map((f) => ({ ...f, isExpanded: expanded })),
    }));
  },

  createFile: (name, parentId = null, fileType = 'graph') => {
    const trimmed = name.trim() || 'Untitled';
    const isCode = fileType === 'code' || !trimmed.endsWith('.arch');
    const newFile: GraphFile = {
      id: generateId(),
      name: trimmed,
      parentId: parentId ?? null,
      variables: [],
      nodes: [],
      edges: [],
      fileType: isCode ? 'code' : 'graph',
      compiledCode: isCode ? (trimmed.endsWith('.json') ? '{\n}' : '# Python script') : '',
    };
    set((state) => ({
      files: [...state.files, newFile],
      openTabIds: state.openTabIds.includes(newFile.id)
        ? state.openTabIds
        : [...state.openTabIds, newFile.id],
      activeFileId: newFile.id,
    }));
  },

  renameFile: (id, newName) => {
    const trimmed = newName.trim();
    if (!trimmed) return;
    set((state) => ({
      files: state.files.map((f) => (f.id === id ? { ...f, name: trimmed } : f)),
    }));
  },

  deleteFile: (id) => {
    set((state) => {
      const target = state.files.find((f) => f.id === id);
      if (id === state.entryFileId || target?.name === 'archide.toml') return state;

      const relPath = target ? normalizeRelPath(getVFSFilePath(target, state.folders)) : '';
      let newFiles = state.files.filter((f) => f.id !== id);
      const newOpenTabs = state.openTabIds.filter((tabId) => tabId !== id);

      // Remove stale links pointing to deleted file
      let nextConfig = state.config;
      if (relPath) {
        const nextLinks = state.config.links.filter(
          (l) => normalizeRelPath(l.arch) !== relPath && normalizeRelPath(l.python) !== relPath
        );
        if (nextLinks.length !== state.config.links.length) {
          nextConfig = { ...state.config, links: nextLinks };
          newFiles = buildConfigTomlFile(newFiles, nextConfig);
        }
      }

      if (newFiles.length === 0) {
        const fallbackId = generateId();
        return {
          files: [{ id: fallbackId, name: 'main.arch', parentId: null, nodes: [], edges: [], fileType: 'graph' }],
          openTabIds: [fallbackId],
          activeFileId: fallbackId,
          config: nextConfig,
        };
      }

      const activeStillExists = newFiles.some((f) => f.id === state.activeFileId);
      const nextActiveId = activeStillExists
        ? state.activeFileId
        : newOpenTabs[0] || newFiles[0].id;

      return {
        files: newFiles,
        openTabIds: newOpenTabs.length > 0 ? newOpenTabs : [nextActiveId],
        activeFileId: nextActiveId,
        config: nextConfig,
      };
    });
  },

  moveItem: (id, isFolder, targetParentId) => {
    set((state) => {
      if (isFolder) {
        if (id === targetParentId) return state;
        return {
          folders: state.folders.map((f) =>
            f.id === id ? { ...f, parentId: targetParentId } : f
          ),
        };
      }
      return {
        files: state.files.map((f) =>
          f.id === id ? { ...f, parentId: targetParentId } : f
        ),
      };
    });
  },

  exportProjectJson: () => {
    const state = get();
    const manifest: ArchIDEProject = {
      name: state.config.projectName || 'ArchIDE_Project',
      version: '1.0.0',
      entry_point: state.entryFileId,
      folders: state.folders,
      files: state.files
        .filter((f) => !f.isPreview)
        .map((f) => ({
          id: f.id,
          name: f.name.endsWith('.json') || f.name.endsWith('.py') || f.name.endsWith('.arch') || f.name.endsWith('.toml')
            ? f.name
            : `${f.name}.json`,
          parentId: f.parentId || null,
          variables: f.variables || [],
          nodes: f.nodes.map((n) => ({
            id: n.id,
            position: n.position || { x: 100, y: 100 },
            data: {
              block_id: (n.data as any)?.block_id || 'input',
              label: (n.data as any)?.label || '',
              varName: (n.data as any)?.varName || '',
              custom_module_id: (n.data as any)?.custom_module_id || '',
              paramValues: (n.data as any)?.paramValues || {},
            },
          })) as any,
          edges: f.edges.map((e) => ({
            id: e.id,
            source: e.source,
            sourceHandle: e.sourceHandle,
            target: e.target,
            targetHandle: e.targetHandle,
          })) as any,
        })),
    };
    return JSON.stringify(manifest, null, 2);
  },

  importProjectJson: (jsonStr: string) => {
    try {
      const data = JSON.parse(jsonStr);
      if (!data || !Array.isArray(data.files) || data.files.length === 0) {
        console.error('Invalid ArchIDE project format');
        return false;
      }
      const folders: Folder[] = Array.isArray(data.folders) ? data.folders : [];
      const files: GraphFile[] = data.files.map((f: any) => ({
        id: f.id || generateId(),
        name: f.name || 'Untitled',
        parentId: f.parentId ?? null,
        variables: migrateParameters(f.variables ?? f.parameters ?? []),
        nodes: (f.nodes || []).map((n: any) => ({
          id: n.id,
          type: 'custom',
          position: n.position || { x: 100, y: 100 },
          data: {
            block_id: n.data?.block_id || n.block_id || 'input',
            label: n.data?.label || n.label || '',
            varName: n.data?.varName || n.varName || '',
            custom_module_id: n.data?.custom_module_id || n.custom_module_id || '',
            paramValues: n.data?.paramValues || n.paramValues || {},
          },
        })),
        edges: (f.edges || []).map((e: any) => ({
          id: e.id || generateId(),
          type: 'tensor',
          source: e.source,
          sourceHandle: e.sourceHandle,
          target: e.target,
          targetHandle: e.targetHandle,
        })),
      }));

      const entryPoint = data.entry_point || data.entryPointId || files[0].id;
      const validEntryId = files.some((f) => f.id === entryPoint || f.name === entryPoint)
        ? files.find((f) => f.id === entryPoint || f.name === entryPoint)?.id || files[0].id
        : files[0].id;

      const graphsFolder = folders.find(
        (f) => f.parentId === null && (f.name === 'graphs' || f.id === get().graphsFolderId)
      );

      set({
        folders,
        files,
        entryFileId: validEntryId,
        openTabIds: [validEntryId],
        activeFileId: validEntryId,
        graphsFolderId: graphsFolder?.id ?? get().graphsFolderId,
      });
      return true;
    } catch (err) {
      console.error('Failed to parse ArchIDE project JSON:', err);
      return false;
    }
  },

  addVariable: (fileId, variable) =>
    set((state) => ({
      files: state.files.map((f) => {
        if (f.id !== fileId) return f;
        const newVar: ArchVariable = { ...variable, id: generateId() };
        return { ...f, variables: [...(f.variables || []), newVar] };
      }),
    })),

  updateVariable: (fileId, varId, updates) =>
    set((state) => ({
      files: state.files.map((f) => {
        if (f.id !== fileId) return f;
        return {
          ...f,
          variables: (f.variables || []).map((v) =>
            v.id === varId ? { ...v, ...updates } : v
          ),
        };
      }),
    })),

  deleteVariable: (fileId, varId) =>
    set((state) => ({
      files: state.files.map((f) => {
        if (f.id !== fileId) return f;
        return { ...f, variables: (f.variables || []).filter((v) => v.id !== varId) };
      }),
    })),

  clearVariableBindings: (fileId, varName) =>
    set((state) => ({
      files: state.files.map((f) => {
        if (f.id !== fileId) return f;
        const binding = `@var:${varName}`;
        return {
          ...f,
          nodes: f.nodes.map((n) => {
            const pv = (n.data?.paramValues as Record<string, any>) || {};
            const hasBinding = Object.values(pv).some((v) => v === binding);
            if (!hasBinding) return n;
            const newPv: Record<string, any> = {};
            for (const [k, v] of Object.entries(pv)) {
              newPv[k] = v === binding ? null : v;
            }
            return { ...n, data: { ...n.data, paramValues: newPv } };
          }),
        };
      }),
    })),
}));
