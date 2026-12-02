/**
 * src/components/CustomNode.tsx
 *
 * This component defines the visual representation of a PyTorch block (layer/function)
 * on the React Flow canvas. It includes:
 * - Dynamic category accent colors
 * - Input/Output handles (`<Handle>`) for connections
 * - A hover tooltip that displays tensor shape inferences for the node's ports
 * - A quick action toolbar for deleting or duplicating the node
 */
import React, { memo, useState, useEffect } from 'react';
import { Handle, Position, useReactFlow, useUpdateNodeInternals } from '@xyflow/react';
import { Trash2, Copy, AlertTriangle, ArrowUpDown, ArrowRightLeft, FlipHorizontal } from 'lucide-react';
import { useEditorStore } from '../lib/store';

// ─── Category accent colors ───────────────────────────────────────────────────
const CATEGORY_COLORS: Record<string, string> = {
  input:   '#4ade80',
  output:  '#f87171',
  conv:    '#60a5fa',
  linear:  '#818cf8',
  relu:    '#a78bfa',
  softmax: '#c084fc',
  gelu:    '#c084fc',
  tanh:    '#c084fc',
  sigmoid: '#c084fc',
  add:     '#fb923c',
  split:   '#34d399',
  pool:    '#2dd4bf',
  norm:    '#facc15',
  batch:   '#facc15',
  layer:   '#facc15',
  dropout: '#94a3b8',
  reshape: '#f472b6',
  default: '#6b7280',
};

function getAccentColor(label: string = ''): string {
  const l = label.toLowerCase();
  for (const key of Object.keys(CATEGORY_COLORS)) {
    if (l.includes(key)) return CATEGORY_COLORS[key];
  }
  return CATEGORY_COLORS.default;
}

function getParamSummary(paramValues: Record<string, any> = {}): string {
  const parts: string[] = [];
  if (paramValues.in_channels !== undefined && paramValues.out_channels !== undefined) {
    parts.push(`${paramValues.in_channels}→${paramValues.out_channels}ch`);
  } else if (paramValues.in_features !== undefined && paramValues.out_features !== undefined) {
    parts.push(`${paramValues.in_features}→${paramValues.out_features}`);
  }
  if (paramValues.kernel_size !== undefined) parts.push(`k${paramValues.kernel_size}`);
  if (paramValues.stride !== undefined && paramValues.stride !== 1) parts.push(`s${paramValues.stride}`);
  if (paramValues.dim !== undefined) parts.push(`dim:${paramValues.dim}`);
  if (paramValues.chunks !== undefined) parts.push(`×${paramValues.chunks}`);
  if (paramValues.num_inputs !== undefined) parts.push(`n:${paramValues.num_inputs}`);
  return parts.join('  ');
}

// Format a shape value:
//   number[]   → "1×64×28×28"       (single tensor — used for output / single-input ports)
//   number[][] → "[1×3×224×224] × [1×3×224×224]"  (multi-input port, one bracket per tensor)
function fmtShape(shape: any): string {
  if (!shape || !Array.isArray(shape) || shape.length === 0) return '';
  // Detect nested array (list-input port stores an array of shapes)
  if (Array.isArray(shape[0])) {
    return (shape as any[][]).map((s) => `[${s.join('\u00d7')}]`).join(' \u00d7 ');
  }
  return (shape as any[]).join('\u00d7');
}

function isAnyShape(shape: any): boolean {
  if (!shape || !Array.isArray(shape) || shape.length === 0) return false;
  if (Array.isArray(shape[0])) {
    return shape.some((s: any[]) => Array.isArray(s) && s.some((d) => String(d).toUpperCase() === 'ANY'));
  }
  return shape.some((d) => String(d).toUpperCase() === 'ANY');
}

function isPureAnyShape(shape: any): boolean {
  if (!shape || !Array.isArray(shape) || shape.length === 0) return false;
  if (Array.isArray(shape[0])) {
    return shape.every((s: any[]) => Array.isArray(s) && s.length > 0 && s.every((d) => String(d).toUpperCase() === 'ANY'));
  }
  return shape.every((d) => String(d).toUpperCase() === 'ANY');
}

function parseStaticShapeParam(raw: any): (number | string)[] | undefined {
  if (raw === undefined || raw === null || raw === '') return undefined;
  if (Array.isArray(raw) && raw.length > 0) return raw;
  const cleaned = String(raw).replace(/[()[\]\s]/g, '');
  if (!cleaned) return undefined;
  const parts = cleaned.split(',').filter(Boolean);
  if (parts.length === 0) return undefined;
  return parts.map((p) => {
    const n = Number(p);
    return Number.isNaN(n) ? p.replace(/^@var:/, '') : n;
  });
}

const COMPLEX_TRANSFORM_BLOCKS = new Set([
  'conv1d',
  'conv2d',
  'linear',
  'embedding',
  'maxpool2d',
  'avgpool2d',
  'adaptiveavgpool2d',
  'flatten',
  'reshape',
  'matmul',
  'cat',
  'split',
  'transpose',
  'unsqueeze',
  'shape_extractor',
  'custom',
  'custom_module',
]);

const CustomNode = ({ id, data, isConnectable }: any) => {
  const { setNodes, setEdges } = useReactFlow();
  const updateNodeInternals = useUpdateNodeInternals();
  const shapeErrorNodeId = useEditorStore((s) => s.shapeErrorNodeId);
  const nodeErrors = useEditorStore((s) => s.nodeErrors);
  const nodeShapes = useEditorStore((s) => s.nodeShapes);
  const [hovered, setHovered] = useState(false);

  const blockId = ((data.block_id as string) || '').toLowerCase().trim();

  const inputs = Array.isArray(data.inputs) && data.inputs.length > 0
    ? data.inputs
    : (blockId === 'input' ? [] : [{ id: 'in', name: 'Input' }]);

  const outputs = Array.isArray(data.outputs) && data.outputs.length > 0
    ? data.outputs
    : (blockId === 'output' ? [] : [{ id: 'out', name: 'Output' }]);

  const paramValues = data.paramValues || {};
  const paramSummary = getParamSummary(paramValues);
  const accent = getAccentColor(data.label);
  const errorMessage = nodeErrors?.[id] || (shapeErrorNodeId === id ? 'Shape mismatch' : null);
  const isError = Boolean(errorMessage);

  const portLayout = data.portLayout || {};
  const isVertical = portLayout.orientation === 'vertical';
  const isFlipped = Boolean(portLayout.flipped);

  // Update react flow internal coordinates when port layout changes
  useEffect(() => {
    updateNodeInternals(id);
  }, [id, isVertical, isFlipped, updateNodeInternals]);

  // Shape data for this node (from last /api/check or /api/compile, falling back to saved inferredShapes)
  const rawShapes = nodeShapes[id] || data.inferredShapes;
  const fallbackInputNodeShape = !rawShapes && blockId === 'input'
    ? parseStaticShapeParam(paramValues.shape)
    : undefined;
  const myShapes: Record<string, any> | undefined = rawShapes || (fallbackInputNodeShape ? { out: fallbackInputNodeShape } : undefined);

  // Build the output & input shape descriptors
  type ShapeLine = { portId: string; portName: string; shape: string; isAny: boolean; isPureAny: boolean };

  const outputShapeLines: ShapeLine[] = outputs
    .map((out: any): ShapeLine => {
      const raw = myShapes?.[out.id] ?? (outputs.length === 1 ? myShapes?.['out'] : undefined);
      return {
        portId: out.id,
        portName: out.name,
        shape: fmtShape(raw),
        isAny: isAnyShape(raw),
        isPureAny: isPureAnyShape(raw),
      };
    })
    .filter((o: ShapeLine) => o.shape !== '');

  const inputShapeLines: ShapeLine[] = inputs
    .map((inp: any): ShapeLine => {
      const raw = myShapes?.[inp.id] ?? (inputs.length === 1 ? myShapes?.['in'] : undefined);
      return {
        portId: inp.id,
        portName: inp.name,
        shape: fmtShape(raw),
        isAny: isAnyShape(raw),
        isPureAny: isPureAnyShape(raw),
      };
    })
    .filter((o: ShapeLine) => o.shape !== '');

  const hasShapeInfo = outputShapeLines.length > 0 || inputShapeLines.length > 0;
  const hasAnyWarning = outputShapeLines.some((o) => o.isAny) || inputShapeLines.some((i) => i.isAny);
  const isComplexTransform = !data.is_functional || COMPLEX_TRANSFORM_BLOCKS.has(blockId) || inputs.length > 1 || outputs.length > 1;

  const handleDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    setNodes((nds) => nds.filter((n) => n.id !== id));
    setEdges((eds) => eds.filter((e) => e.source !== id && e.target !== id));
  };

  const handleDuplicate = (e: React.MouseEvent) => {
    e.stopPropagation();
    setNodes((nds) => {
      const src = nds.find((n) => n.id === id);
      if (!src) return nds;
      return [
        ...nds,
        {
          ...src,
          id: `node_${Date.now()}`,
          position: { x: src.position.x + 32, y: src.position.y + 32 },
          selected: false,
        },
      ];
    });
  };

  const handleToggleOrientation = (e: React.MouseEvent) => {
    e.stopPropagation();
    const next = isVertical ? 'horizontal' : 'vertical';
    setNodes((nds) =>
      nds.map((n) =>
        n.id === id
          ? { ...n, data: { ...n.data, portLayout: { ...(n.data.portLayout || {}), orientation: next } } }
          : n
      )
    );
  };

  const handleToggleFlip = (e: React.MouseEvent) => {
    e.stopPropagation();
    setNodes((nds) =>
      nds.map((n) =>
        n.id === id
          ? { ...n, data: { ...n.data, portLayout: { ...(n.data.portLayout || {}), flipped: !isFlipped } } }
          : n
      )
    );
  };

  // Compute the effective variable name shown on the card
  const rawVar = ((data.varName as string) || "").trim();
  const effectiveVar = rawVar
    ? rawVar.toLowerCase().replace(/[^a-z0-9_]/g, "_").replace(/^[^a-z_]/, "x_$&")
    : null;

  // Handle positions
  const inputPosition = isVertical
    ? (isFlipped ? Position.Bottom : Position.Top)
    : (isFlipped ? Position.Right : Position.Left);

  const outputPosition = isVertical
    ? (isFlipped ? Position.Top : Position.Bottom)
    : (isFlipped ? Position.Left : Position.Right);

  // Handle container styling
  const inputContainerClass = isVertical
    ? (isFlipped
        ? 'absolute bottom-0 left-0 right-0 flex flex-row justify-evenly -mb-[5px] z-10'
        : 'absolute top-0 left-0 right-0 flex flex-row justify-evenly -mt-[5px] z-10')
    : (isFlipped
        ? 'absolute right-0 top-0 bottom-0 flex flex-col justify-evenly -mr-[5px] z-10'
        : 'absolute left-0 top-0 bottom-0 flex flex-col justify-evenly -ml-[5px] z-10');

  const outputContainerClass = isVertical
    ? (isFlipped
        ? 'absolute top-0 left-0 right-0 flex flex-row justify-evenly -mt-[5px] z-10'
        : 'absolute bottom-0 left-0 right-0 flex flex-row justify-evenly -mb-[5px] z-10')
    : (isFlipped
        ? 'absolute left-0 top-0 bottom-0 flex flex-col justify-evenly -ml-[5px] z-10'
        : 'absolute right-0 top-0 bottom-0 flex flex-col justify-evenly -mr-[5px] z-10');

  return (
    <div
      style={{
        borderColor: isError ? '#e54545' : '#3a3a3a',
        boxShadow: isError
          ? '0 0 0 1px rgba(229,69,69,0.4), 0 4px 12px rgba(0,0,0,0.5)'
          : '0 4px 12px rgba(0,0,0,0.5)',
      }}
      className={`group relative bg-[#252525] border rounded-[3px] min-w-[164px] flex ${
        isVertical ? 'flex-col' : 'flex-row'
      } transition-all duration-150 hover:border-[#505050]`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      {/* Category accent strip */}
      <div
        className={isVertical ? 'h-[3px] rounded-t-[3px] w-full flex-shrink-0' : 'w-[3px] rounded-l-[3px] flex-shrink-0'}
        style={{ background: isError ? '#e54545' : accent }}
      />

      {/* Error badge */}
      {isError && (
        <div className="absolute -top-6 left-0 flex items-center gap-1 bg-[#e54545] text-white text-[10px] font-medium px-2 py-0.5 rounded-sm shadow-md whitespace-nowrap z-20">
          <AlertTriangle className="w-2.5 h-2.5" />
          {errorMessage?.startsWith('In submodule') ? 'Submodule error' : 'Shape mismatch'}
        </div>
      )}

      {/* Quick action toolbar (visible on hover) */}
      <div className="absolute -top-[22px] right-0 opacity-0 group-hover:opacity-100 transition-opacity flex items-center gap-0.5 bg-[#2a2a2a] border border-[#3a3a3a] rounded-sm px-1 py-0.5 shadow-md z-20">
        <button
          onClick={handleToggleOrientation}
          title={`Orientation: ${isVertical ? 'Vertical (Top/Bottom)' : 'Horizontal (Left/Right)'} - Click to toggle`}
          className="p-0.5 text-[#888] hover:text-[#38bdf8] transition-colors"
        >
          {isVertical ? <ArrowUpDown className="w-3 h-3 text-[#38bdf8]" /> : <ArrowRightLeft className="w-3 h-3" />}
        </button>
        <button
          onClick={handleToggleFlip}
          title={`Flip Ports: ${isFlipped ? 'Flipped' : 'Normal'} - Click to flip`}
          className={`p-0.5 transition-colors ${isFlipped ? 'text-[#eab308]' : 'text-[#888] hover:text-[#e2e2e2]'}`}
        >
          <FlipHorizontal className="w-3 h-3" />
        </button>
        <button
          onClick={handleDuplicate}
          title="Duplicate"
          className="p-0.5 text-[#888] hover:text-[#e2e2e2] transition-colors"
        >
          <Copy className="w-3 h-3" />
        </button>
        <button
          onClick={handleDelete}
          title="Delete"
          className="p-0.5 text-[#888] hover:text-[#e54545] transition-colors"
        >
          <Trash2 className="w-3 h-3" />
        </button>
      </div>

      {/* Input handles */}
      <div className={inputContainerClass}>
        {inputs.map((inp: any) => {
          const rawIn = myShapes?.[inp.id] ?? (inputs.length === 1 ? myShapes?.['in'] : undefined);
          const inShape = fmtShape(rawIn);
          const inAny = isAnyShape(rawIn);
          return (
            <div key={inp.id} className="relative group/h flex items-center justify-center">
              <Handle
                type="target"
                position={inputPosition}
                id={inp.id}
                isConnectable={isConnectable}
                className="!w-2.5 !h-2.5 !bg-[#505050] !border-[1.5px] !border-[#1e1e1e] !relative !transform-none hover:!bg-[#2d8cf0] transition-colors"
              />
              <span className={`absolute pointer-events-none text-[10px] ${inAny ? 'text-[#f59e0b] border-[#f59e0b]/50' : 'text-[#aaa] border-[#3a3a3a]'} bg-[#1e1e1e] border px-1.5 py-px rounded-sm whitespace-nowrap opacity-0 group-hover/h:opacity-100 transition-opacity z-30 ${
                isVertical
                  ? (isFlipped ? 'bottom-4' : 'top-4')
                  : (isFlipped ? 'right-4' : 'left-4')
              }`}>
                {inp.name}{inShape ? ` · ${inShape}` : ''}
              </span>
            </div>
          );
        })}
      </div>

      {/* Main content */}
      <div className="flex-1 px-3 py-2 flex flex-col gap-1 min-w-0">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[12px] font-semibold text-[#e2e2e2] truncate leading-none">
            {data.label}
          </span>
          <span className="text-[9px] font-mono text-[#666] uppercase tracking-wider shrink-0">
            {data.is_functional ? 'func' : 'layer'}
          </span>
        </div>

        {/* Output variable badge */}
        <span
          className="text-[10px] font-mono truncate leading-none flex items-center gap-1"
          style={{ color: effectiveVar ? '#2d8cf0' : '#666' }}
          title={effectiveVar ? `Output variable: ${effectiveVar}` : 'Output variable: auto-generated (x_<id>)'}
        >
          <span className="text-[9px] text-[#555]">var:</span>
          <span>{effectiveVar || 'auto'}</span>
        </span>

        {paramSummary ? (
          <span className="text-[10px] font-mono text-[#888] truncate leading-none">
            {paramSummary}
          </span>
        ) : null}

        {/* On-card tensor dimension badge */}
        {hasShapeInfo && (
          <div className="mt-0.5 pt-1 border-t border-[#323232] flex flex-col gap-0.5">
            {(() => {
              const inLine = inputShapeLines[0];
              const outLine = outputShapeLines[0];
              const allInStr = inputShapeLines.map((l) => (l.shape.startsWith('[') ? l.shape : `[${l.shape}]`)).join(' ');
              const allOutStr = outputShapeLines.map((l) => `[${l.shape}]`).join(' ');

              // Case 1: Both input and output shapes are pure ANY (unconnected node or poisoned downstream node)
              if (
                (inputShapeLines.length === 0 || inputShapeLines.every((l) => l.isPureAny)) &&
                (outputShapeLines.length === 0 || outputShapeLines.every((l) => l.isPureAny))
              ) {
                return (
                  <div
                    className="flex items-center gap-1 text-[9.5px] font-mono text-[#f59e0b] bg-[#f59e0b]/10 border border-[#f59e0b]/30 rounded-[2px] px-1.5 py-0.5 leading-tight"
                    title="Tensor shape resolved to ANY (unconnected input, dynamic/opaque module, or upstream error)"
                  >
                    <AlertTriangle className="w-2.5 h-2.5 shrink-0 text-[#f59e0b]" />
                    <span className="truncate">ANY · Unresolved</span>
                  </div>
                );
              }

              // Case 2: Source node (e.g. Input, Arange) — only output shape
              if (inputShapeLines.length === 0 && outLine) {
                return (
                  <div
                    className="flex items-center justify-between gap-1.5 bg-[#1b1b1b] border border-[#333] rounded-[2px] px-1.5 py-0.5 text-[9.5px] font-mono leading-tight"
                    title={`Output shape: [${outLine.shape}]`}
                  >
                    <span className="text-[8.5px] uppercase text-[#666] shrink-0">out</span>
                    <span className={`truncate ${outLine.isAny ? 'text-[#f59e0b]' : 'text-[#4ade80]'}`}>
                      {allOutStr}
                    </span>
                  </div>
                );
              }

              // Case 3: Sink node (e.g. Output) — only input shape
              if (outputShapeLines.length === 0 && inLine) {
                return (
                  <div
                    className="flex items-center justify-between gap-1.5 bg-[#1b1b1b] border border-[#333] rounded-[2px] px-1.5 py-0.5 text-[9.5px] font-mono leading-tight"
                    title={`Input shape: ${allInStr}`}
                  >
                    <span className="text-[8.5px] uppercase text-[#666] shrink-0">in</span>
                    <span className={`truncate ${inLine.isAny ? 'text-[#f59e0b]' : 'text-[#60a5fa]'}`}>
                      {allInStr}
                    </span>
                  </div>
                );
              }

              // Case 4: Node with both input and output shapes
              if (inLine && outLine) {
                const shapesDiffer = allInStr !== allOutStr;
                const showTransform = shapesDiffer || isComplexTransform || hasAnyWarning;

                if (showTransform) {
                  return (
                    <div
                      className={`flex items-center gap-1 rounded-[2px] px-1.5 py-0.5 text-[9.5px] font-mono leading-tight border ${
                        hasAnyWarning
                          ? 'bg-[#f59e0b]/10 border-[#f59e0b]/30'
                          : 'bg-[#1b1b1b] border-[#333]'
                      }`}
                      title={`Shape transform: ${allInStr} → ${allOutStr}`}
                    >
                      {hasAnyWarning && <AlertTriangle className="w-2.5 h-2.5 shrink-0 text-[#f59e0b]" />}
                      <span className={`truncate ${inLine.isAny ? 'text-[#f59e0b]' : 'text-[#60a5fa]'}`}>
                        {inLine.shape}
                      </span>
                      <span className="text-[#666] shrink-0">→</span>
                      <span className={`truncate ${outLine.isAny ? 'text-[#f59e0b]' : 'text-[#4ade80]'}`}>
                        {outLine.shape}
                      </span>
                    </div>
                  );
                }

                // Shape-preserving functional op (e.g., ReLU, GELU, Dropout)
                return (
                  <div
                    className="flex items-center justify-between gap-1.5 bg-[#1b1b1b] border border-[#333] rounded-[2px] px-1.5 py-0.5 text-[9.5px] font-mono leading-tight"
                    title={`Tensor shape: [${outLine.shape}]`}
                  >
                    <span className="text-[8.5px] uppercase text-[#666] shrink-0">dim</span>
                    <span className="text-[#4ade80] truncate">[{outLine.shape}]</span>
                  </div>
                );
              }

              return null;
            })()}
          </div>
        )}

        {/* Inline error message on the card so errors are never missed */}
        {isError && errorMessage && (
          <div
            className="mt-0.5 flex items-start gap-1 bg-[#e54545]/15 border border-[#e54545]/40 rounded-[2px] px-1.5 py-1 text-[9.5px] font-mono text-[#fca5a5] leading-snug max-w-[220px]"
            title={errorMessage}
          >
            <AlertTriangle className="w-2.5 h-2.5 shrink-0 text-[#e54545] mt-0.5" />
            <span className="line-clamp-2 break-words">{errorMessage}</span>
          </div>
        )}
      </div>

      {/* Output handles */}
      <div className={outputContainerClass}>
        {outputs.map((out: any) => {
          const rawOut = myShapes?.[out.id] ?? (outputs.length === 1 ? myShapes?.['out'] : undefined);
          const outShape = fmtShape(rawOut);
          const outAny = isAnyShape(rawOut);
          return (
            <div key={out.id} className="relative group/h flex items-center justify-center">
              <span className={`absolute pointer-events-none text-[10px] ${outAny ? 'text-[#f59e0b] border-[#f59e0b]/50' : 'text-[#aaa] border-[#3a3a3a]'} bg-[#1e1e1e] border px-1.5 py-px rounded-sm whitespace-nowrap opacity-0 group-hover/h:opacity-100 transition-opacity z-30 ${
                isVertical
                  ? (isFlipped ? 'top-4' : 'bottom-4')
                  : (isFlipped ? 'left-4' : 'right-4')
              }`}>
                {out.name}{outShape ? ` · ${outShape}` : ''}
              </span>
              <Handle
                type="source"
                position={outputPosition}
                id={out.id}
                isConnectable={isConnectable}
                className="!w-2.5 !h-2.5 !bg-[#505050] !border-[1.5px] !border-[#1e1e1e] !relative !transform-none hover:!bg-[#2d8cf0] transition-colors"
              />
            </div>
          );
        })}
      </div>

      {/* ── Shape & Error tooltip — appears below the node on hover ─────────── */}
      {hovered && (hasShapeInfo || isError) && (
        <div
          className="absolute left-1/2 -translate-x-1/2 pointer-events-none z-40"
          style={{ top: 'calc(100% + 8px)' }}
        >
          <div className={`bg-[#1a1a1a] border ${isError ? 'border-[#e54545]' : hasAnyWarning ? 'border-[#f59e0b]/60' : 'border-[#3a3a3a]'} rounded-[3px] shadow-xl px-3 py-2 min-w-[160px] max-w-[280px]`}>
            {/* Error details */}
            {isError && errorMessage && (
              <div className={hasShapeInfo ? 'mb-2 pb-1.5 border-b border-[#2a2a2a]' : ''}>
                <div className="flex items-center gap-1 text-[8px] uppercase tracking-wider text-[#e54545] font-semibold mb-0.5">
                  <AlertTriangle className="w-2.5 h-2.5" />
                  <span>Shape Error</span>
                </div>
                <div className="text-[10px] font-mono text-[#fca5a5] break-words leading-snug">
                  {errorMessage}
                </div>
              </div>
            )}

            {/* ANY fallback warning */}
            {!isError && hasAnyWarning && (
              <div className="mb-2 pb-1.5 border-b border-[#2a2a2a]">
                <div className="flex items-center gap-1 text-[8px] uppercase tracking-wider text-[#f59e0b] font-semibold mb-0.5">
                  <AlertTriangle className="w-2.5 h-2.5" />
                  <span>Unresolved Dimension (ANY)</span>
                </div>
                <div className="text-[9.5px] text-[#d4d4d4]/80 leading-snug">
                  Shape fell back to ANY. Check for disconnected inputs, dynamic modules, or upstream shape errors.
                </div>
              </div>
            )}

            {/* Output shapes */}
            {outputShapeLines.length > 0 && (
              <div className="mb-1">
                <div className="text-[8px] uppercase tracking-wider text-[#555] mb-1">Output shape</div>
                {outputShapeLines.map(({ portName, shape, isAny }) => (
                  <div key={portName} className="flex items-center justify-between gap-3">
                    {outputShapeLines.length > 1 && (
                      <span className="text-[9px] text-[#666]">{portName}</span>
                    )}
                    <span className={`text-[11px] font-mono ml-auto ${isAny ? 'text-[#f59e0b]' : 'text-[#4ade80]'}`}>
                      [{shape}]
                    </span>
                  </div>
                ))}
              </div>
            )}

            {/* Input shapes (for multi-input nodes like Add) */}
            {inputShapeLines.length > 0 && (
              <div className={outputShapeLines.length > 0 ? 'border-t border-[#2a2a2a] pt-1 mt-1' : ''}>
                <div className="text-[8px] uppercase tracking-wider text-[#555] mb-1">Input shapes</div>
                {inputShapeLines.map(({ portName, shape, isAny }) => (
                  <div key={portName} className="flex items-center justify-between gap-3">
                    <span className="text-[9px] text-[#666]">{portName}</span>
                    {/* Multi-input shapes already carry per-tensor brackets from fmtShape */}
                    <span className={`text-[11px] font-mono ${isAny ? 'text-[#f59e0b]' : 'text-[#60a5fa]'}`}>
                      {shape.startsWith('[') ? shape : `[${shape}]`}
                    </span>
                  </div>
                ))}
              </div>
            )}

            {/* Small arrow pointing up */}
            <div
              className={`absolute left-1/2 -translate-x-1/2 -top-[5px] w-2.5 h-2.5 bg-[#1a1a1a] border-t border-l ${isError ? 'border-[#e54545]' : hasAnyWarning ? 'border-[#f59e0b]/60' : 'border-[#3a3a3a]'} rotate-45`}
            />
          </div>
        </div>
      )}
    </div>
  );
};

export default memo(CustomNode);
