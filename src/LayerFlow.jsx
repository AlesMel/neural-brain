import React, { useMemo } from "react";

const COLOR_SCHEMES = {
  aurora: ["#0ea5e9", "#6366f1", "#a855f7", "#ec4899", "#f59e0b"],
  magma: ["#fb923c", "#f97316", "#dc2626", "#b91c1c", "#7f1d1d"],
  nebula: ["#22d3ee", "#38bdf8", "#818cf8", "#c084fc", "#f472b6"],
};

const clamp01 = (value) => Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0));

const buildLayers = (graph) => {
  const nodes = graph?.nodes ?? [];
  if (!nodes.length) return [];

  const bucket = new Map();
  nodes.forEach((node) => {
    const idx = Number.isFinite(node.layer) ? node.layer : 0;
    if (!bucket.has(idx)) bucket.set(idx, { layerIdx: idx, nodes: [] });
    bucket.get(idx).nodes.push(node);
  });

  const sorted = [...bucket.values()].sort((a, b) => a.layerIdx - b.layerIdx);
  return sorted.map((entry) => ({
    layerIdx: entry.layerIdx,
    count: entry.nodes.length,
    avgActivation:
      entry.nodes.reduce((acc, node) => acc + clamp01(node.activation ?? 0.5), 0) /
      Math.max(1, entry.nodes.length),
  }));
};

export default function LayerFlow({ graph, colorScheme = "aurora" }) {
  const layers = useMemo(() => buildLayers(graph), [graph]);
  const palette = COLOR_SCHEMES[colorScheme] ?? COLOR_SCHEMES.aurora;
  const maxCount = useMemo(
    () => layers.reduce((acc, layer) => Math.max(acc, layer.count), 1),
    [layers]
  );

  const layout = useMemo(() => {
    const laneStart = 80;
    const maxWidth = 360;
    const spacing = 70;
    return layers.map((layer, idx) => {
      const width = 60 + (layer.count / maxCount) * maxWidth;
      return {
        ...layer,
        x: laneStart,
        y: 60 + idx * spacing,
        width,
      };
    });
  }, [layers, maxCount]);

  const svgHeight = layout.length ? layout[layout.length - 1].y + 80 : 220;
  const totalNodes = layers.reduce((acc, layer) => acc + layer.count, 0);

  return (
    <div className="layer-flow">
      <div className="flow-meta">
        <div>
          <span>Layers</span>
          <strong>{layers.length}</strong>
        </div>
        <div>
          <span>Total nodes</span>
          <strong>{totalNodes}</strong>
        </div>
        <div>
          <span>Top density</span>
          <strong>
            {layers.length ? `${Math.round((layers[0].count / Math.max(1, totalNodes)) * 100)}%` : "—"}
          </strong>
        </div>
      </div>

      {layout.length ? (
        <>
          <svg className="flow-canvas" viewBox={`0 0 640 ${svgHeight}`} role="img">
            <defs>
              {layout.map((layer, idx) => (
                <linearGradient
                  key={`grad-${layer.layerIdx}`}
                  id={`layerGradient-${layer.layerIdx}`}
                  x1="0%"
                  x2="100%"
                  y1="0%"
                  y2="0%"
                >
                  <stop offset="0%" stopColor={palette[idx % palette.length]} stopOpacity="0.65" />
                  <stop offset="100%" stopColor={palette[(idx + 1) % palette.length]} stopOpacity="0.95" />
                </linearGradient>
              ))}
            </defs>

            {layout.slice(0, -1).map((layer, idx) => {
              const next = layout[idx + 1];
              const x1 = layer.x + layer.width;
              const y1 = layer.y;
              const x2 = next.x;
              const y2 = next.y;
              const d = `M ${x1} ${y1} C ${x1 + 80} ${y1}, ${x2 - 80} ${y2}, ${x2} ${y2}`;
              return (
                <path
                  key={`flow-${layer.layerIdx}`}
                  d={d}
                  fill="none"
                  stroke={palette[(idx + 1) % palette.length]}
                  strokeOpacity="0.4"
                  strokeWidth={6}
                />
              );
            })}

            {layout.map((layer) => (
              <g key={`layer-${layer.layerIdx}`}>
                <rect
                  x={layer.x}
                  y={layer.y - 20}
                  rx={20}
                  ry={20}
                  width={layer.width}
                  height={40}
                  fill={`url(#layerGradient-${layer.layerIdx})`}
                  opacity={0.95}
                />
                <text x={layer.x + 12} y={layer.y - 4} className="flow-label">
                  {`Layer ${layer.layerIdx + 1}`}
                </text>
                <text x={layer.x + 12} y={layer.y + 14} className="flow-sub">
                  {layer.count} nodes • avg activation {(layer.avgActivation * 100).toFixed(0)}%
                </text>
              </g>
            ))}
          </svg>

          <div className="flow-grid">
            {layout.slice(0, 4).map((layer) => (
              <div key={`flow-card-${layer.layerIdx}`}>
                <span>{`Layer ${layer.layerIdx + 1}`}</span>
                <strong>{layer.count} nodes</strong>
                <small>Activation {(layer.avgActivation * 100).toFixed(0)}%</small>
              </div>
            ))}
          </div>
        </>
      ) : (
        <p className="panel-empty flow-empty">Load a model to generate the layer flow map.</p>
      )}
    </div>
  );
}
