import type { ArchConfig, ArchLink } from './types';

export function normalizeRelPath(path: string): string {
  if (!path) return '';
  let cleaned = String(path).replace(/\\/g, '/').trim();
  while (cleaned.startsWith('./')) {
    cleaned = cleaned.slice(2);
  }
  cleaned = cleaned.replace(/^\/+/, '').replace(/\/+/g, '/');
  return cleaned;
}

export function stripGraphsPrefix(archPath: string, graphsDir = 'graphs'): string {
  let p = normalizeRelPath(archPath);
  const prefix = normalizeRelPath(graphsDir).replace(/\/+$/, '') + '/';
  if (p.startsWith(prefix)) {
    p = p.slice(prefix.length);
  }
  if (p.endsWith('.arch')) {
    p = p.slice(0, -5);
  }
  return p;
}

function unquoteTomlString(raw: string): string {
  const s = raw.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, '\\');
  }
  return s;
}

function parseTomlStringArray(raw: string): string[] {
  const s = raw.trim();
  if (!s.startsWith('[') || !s.endsWith(']')) return [];
  const inner = s.slice(1, -1).trim();
  if (!inner) return [];
  const items: string[] = [];
  let cur = '';
  let inQuote: string | null = null;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (inQuote) {
      if (ch === '\\' && i + 1 < inner.length) {
        cur += ch + inner[++i];
      } else if (ch === inQuote) {
        cur += ch;
        inQuote = null;
      } else {
        cur += ch;
      }
    } else {
      if (ch === '"' || ch === "'") {
        inQuote = ch;
        cur += ch;
      } else if (ch === ',') {
        const val = normalizeRelPath(unquoteTomlString(cur));
        if (val) items.push(val);
        cur = '';
      } else {
        cur += ch;
      }
    }
  }
  if (cur.trim()) {
    const val = normalizeRelPath(unquoteTomlString(cur));
    if (val) items.push(val);
  }
  return items;
}

export function createDefaultConfig(projectName = 'workspace'): ArchConfig {
  return {
    projectName,
    entryGraph: 'graphs/main.arch',
    graphsDir: 'graphs',
    links: [],
    modules: {},
  };
}

export function parseArchideToml(raw: string, fallbackName = 'workspace'): ArchConfig {
  const config = createDefaultConfig(fallbackName);
  if (!raw || !raw.trim()) return config;

  let section = '';
  let currentLink: Partial<ArchLink> | null = null;
  const parsedLinks: ArchLink[] = [];

  const flushLink = () => {
    if (currentLink && currentLink.python && currentLink.arch) {
      parsedLinks.push({
        id: currentLink.id || `link_${parsedLinks.length + 1}`,
        python: normalizeRelPath(currentLink.python),
        arch: normalizeRelPath(currentLink.arch),
        subgraphs: currentLink.subgraphs || [],
        sync: Boolean(currentLink.sync),
      });
    }
    currentLink = null;
  };

  for (const rawLine of raw.split(/\r?\n/)) {
    // Strip inline comments outside quotes
    let line = '';
    let quote: string | null = null;
    for (let i = 0; i < rawLine.length; i++) {
      const c = rawLine[i];
      if (quote) {
        if (c === '\\' && i + 1 < rawLine.length) {
          line += c + rawLine[++i];
        } else {
          if (c === quote) quote = null;
          line += c;
        }
      } else {
        if (c === '"' || c === "'") {
          quote = c;
          line += c;
        } else if (c === '#') {
          break;
        } else {
          line += c;
        }
      }
    }

    const trimmed = line.trim();
    if (!trimmed) continue;

    if (trimmed === '[[links]]') {
      flushLink();
      section = 'links';
      currentLink = { subgraphs: [], sync: false };
      continue;
    }

    if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
      flushLink();
      section = trimmed.slice(1, -1).trim();
      continue;
    }

    const eqIdx = trimmed.indexOf('=');
    if (eqIdx === -1) continue;
    const key = unquoteTomlString(trimmed.slice(0, eqIdx).trim());
    const valRaw = trimmed.slice(eqIdx + 1).trim();

    if (section === 'project') {
      if (key === 'name') config.projectName = unquoteTomlString(valRaw) || fallbackName;
      if (key === 'entry_graph') {
        const eg = normalizeRelPath(unquoteTomlString(valRaw));
        if (eg) config.entryGraph = eg.endsWith('.arch') ? eg : `${eg}.arch`;
      }
    } else if (section === 'directories') {
      if (key === 'graphs_dir') {
        const gd = normalizeRelPath(unquoteTomlString(valRaw)).replace(/\/+$/, '');
        if (gd) config.graphsDir = gd;
      }
    } else if (section === 'links' && currentLink) {
      if (key === 'id') currentLink.id = unquoteTomlString(valRaw);
      else if (key === 'python') currentLink.python = normalizeRelPath(unquoteTomlString(valRaw));
      else if (key === 'arch') currentLink.arch = normalizeRelPath(unquoteTomlString(valRaw));
      else if (key === 'subgraphs') currentLink.subgraphs = parseTomlStringArray(valRaw);
      else if (key === 'sync') currentLink.sync = valRaw.toLowerCase() === 'true';
    } else if (section === 'modules') {
      const target = normalizeRelPath(unquoteTomlString(valRaw));
      if (key && target) config.modules[key] = target;
    }
  }

  flushLink();
  config.links = parsedLinks;
  return config;
}

function tomlQuote(val: string): string {
  return `"${String(val).replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

function tomlKey(key: string): string {
  return /^[A-Za-z0-9_-]+$/.test(key) ? key : tomlQuote(key);
}

export function serializeArchideToml(config: ArchConfig): string {
  const graphsDir = normalizeRelPath(config.graphsDir).replace(/\/+$/, '') || 'graphs';
  const entryGraph = normalizeRelPath(config.entryGraph) || `${graphsDir}/main.arch`;

  const lines: string[] = [
    '[project]',
    `name = ${tomlQuote(config.projectName || 'workspace')}`,
    `entry_graph = ${tomlQuote(entryGraph)}`,
    '',
    '[directories]',
    `graphs_dir = ${tomlQuote(graphsDir)}`,
  ];

  for (const link of config.links) {
    lines.push('');
    lines.push('[[links]]');
    lines.push(`id = ${tomlQuote(link.id)}`);
    lines.push(`python = ${tomlQuote(normalizeRelPath(link.python))}`);
    lines.push(`arch = ${tomlQuote(normalizeRelPath(link.arch))}`);
    const subs = (link.subgraphs || [])
      .map((s) => normalizeRelPath(s))
      .filter(Boolean)
      .map(tomlQuote)
      .join(', ');
    lines.push(`subgraphs = [${subs}]`);
    lines.push(`sync = ${link.sync ? 'true' : 'false'}`);
  }

  const moduleEntries = Object.entries(config.modules || {}).sort(([a], [b]) => a.localeCompare(b));
  if (moduleEntries.length > 0) {
    lines.push('');
    lines.push('[modules]');
    for (const [alias, target] of moduleEntries) {
      lines.push(`${tomlKey(alias)} = ${tomlQuote(normalizeRelPath(target))}`);
    }
  }

  lines.push('');
  return lines.join('\n');
}

export function serverConfigToArchConfig(raw: any, fallbackName = 'workspace'): ArchConfig {
  if (!raw || typeof raw !== 'object') return createDefaultConfig(fallbackName);
  return {
    projectName: String(raw.project_name || raw.projectName || fallbackName),
    entryGraph: normalizeRelPath(raw.entry_graph || raw.entryGraph || 'graphs/main.arch'),
    graphsDir: normalizeRelPath(raw.graphs_dir || raw.graphsDir || 'graphs').replace(/\/+$/, '') || 'graphs',
    links: Array.isArray(raw.links)
      ? raw.links.map((l: any, idx: number) => ({
          id: String(l.id || `link_${idx + 1}`),
          python: normalizeRelPath(l.python || ''),
          arch: normalizeRelPath(l.arch || ''),
          subgraphs: Array.isArray(l.subgraphs) ? l.subgraphs.map((s: any) => normalizeRelPath(String(s))).filter(Boolean) : [],
          sync: Boolean(l.sync),
        }))
      : [],
    modules: raw.modules && typeof raw.modules === 'object' ? { ...raw.modules } : {},
  };
}
