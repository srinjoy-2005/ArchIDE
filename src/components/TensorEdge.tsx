/**
 * src/components/TensorEdge.tsx
 *
 * This component defines the custom edge (connection) between nodes in the graph.
 * It extends the default Bezier path with interactive features:
 * - An invisible wider hit area for easier hovering
 * - A tooltip (EdgeLabelRenderer) that shows the exact tensor shape flowing through this edge
 * - Highlight states when hovered or selected
 */
import React, { useState } from 'react';
import {
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  getSmoothStepPath,
  Position,
  useReactFlow,
} from '@xyflow/react';
import { useEditorStore } from '../lib/store';

// Format shape array → "1×64×28×28"
function fmtShape(shape: number[] | undefined): string {
  if (!shape || shape.length === 0) return '';
  return shape.join('×');
}

interface TensorEdgeProps {
  id: string;
  sourceX: number;
  sourceY: number;
  targetX: number;
  targetY: number;
  sourcePosition: any;
  targetPosition: any;
  source: string;
  sourceHandleId?: string | null;
  style?: React.CSSProperties;
  markerEnd?: string;
  selected?: boolean;
}

const TensorEdge = ({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  source,
  sourceHandleId,
  style,
  markerEnd,
  selected,
}: TensorEdgeProps) => {
  const [hovered, setHovered] = useState(false);
  const nodeShapes = useEditorStore((s) => s.nodeShapes);
  const edgeRouting = useEditorStore((s) => s.edgeRouting);

  const srcPos = sourcePosition || Position.Right;
  const tgtPos = targetPosition || Position.Left;

  const [edgePath, labelX, labelY] = edgeRouting === 'step'
    ? getSmoothStepPath({
        sourceX,
        sourceY,
        sourcePosition: srcPos,
        targetX,
        targetY,
        targetPosition: tgtPos,
        borderRadius: 0,
      })
    : getBezierPath({
        sourceX,
        sourceY,
        sourcePosition: srcPos,
        targetX,
        targetY,
        targetPosition: tgtPos,
      });

  // The shape flowing through this edge = output shape of the source node at the source handle
  const handleId = sourceHandleId || 'out';
  const shape = nodeShapes[source]?.[handleId] ?? nodeShapes[source]?.['out'];
  const shapeStr = fmtShape(shape);
  const hasShape = shapeStr !== '';
  const isAny = Array.isArray(shape) && shape.some((d: any) => String(d).toUpperCase() === 'ANY');
  const accentColor = isAny ? '#f59e0b' : '#2d8cf0';

  return (
    <>
      {/* Invisible wider hit area for hover detection */}
      <path
        d={edgePath}
        fill="none"
        stroke="transparent"
        strokeWidth={16}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        style={{ cursor: 'default' }}
      />

      {/* Actual visible edge */}
      <BaseEdge
        id={id}
        path={edgePath}
        markerEnd={markerEnd}
        style={{
          ...style,
          stroke: hovered
            ? accentColor
            : isAny
            ? 'rgba(245, 158, 11, 0.5)'
            : selected
            ? '#505050'
            : '#3a3a3a',
          strokeWidth: hovered || selected ? 1.5 : 1,
          transition: 'stroke 0.15s, stroke-width 0.15s',
        }}
      />

      {/* Shape label — appears at edge midpoint on hover */}
      {hovered && hasShape && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: 'absolute',
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
              pointerEvents: 'none',
              zIndex: 50,
            }}
            onMouseEnter={() => setHovered(true)}
          >
            <div className={`flex items-center gap-1.5 bg-[#1a1a1a] border ${isAny ? 'border-[#f59e0b]/60' : 'border-[#2d8cf0]/50'} rounded-[3px] px-2.5 py-1 shadow-xl whitespace-nowrap`}>
              {/* Tensor icon */}
              <svg width="10" height="10" viewBox="0 0 10 10" className="flex-shrink-0">
                <rect x="0" y="0" width="4.5" height="4.5" rx="0.5" fill={accentColor} opacity="0.8" />
                <rect x="5.5" y="0" width="4.5" height="4.5" rx="0.5" fill={accentColor} opacity="0.5" />
                <rect x="0" y="5.5" width="4.5" height="4.5" rx="0.5" fill={accentColor} opacity="0.5" />
                <rect x="5.5" y="5.5" width="4.5" height="4.5" rx="0.5" fill={accentColor} opacity="0.3" />
              </svg>
              <span className={`text-[11px] font-mono ${isAny ? 'text-[#f59e0b]' : 'text-[#7ec8e3]'}`}>
                [{shapeStr}{isAny ? ' · unresolved' : ''}]
              </span>
            </div>
          </div>
        </EdgeLabelRenderer>
      )}

      {/* Always-visible small dot at midpoint when shape is known (subtle indicator) */}
      {hasShape && !hovered && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: 'absolute',
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
              pointerEvents: 'none',
              zIndex: 10,
            }}
          >
            <div
              className={`w-1.5 h-1.5 rounded-full ${isAny ? 'bg-[#f59e0b] opacity-80' : 'bg-[#2d8cf0] opacity-40'}`}
            />
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
};

export default TensorEdge;
