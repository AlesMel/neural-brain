import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useThemeMode } from "../theme/useThemeMode.js";

const ACTIVATIONS = [
  { id: "relu", label: "ReLU" },
  { id: "tanh", label: "tanh" },
  { id: "linear", label: "Linear" },
];

const ACTIVATION_LABELS = ACTIVATIONS.reduce((acc, item) => {
  acc[item.id] = item.label;
  return acc;
}, {});

const clamp01 = (value) => Math.min(1, Math.max(0, value));

const HEATMAP_GRADIENT = ["#0ea5e9", "#38bdf8", "#818cf8", "#f472b6", "#fb923c", "#facc15"];

const CLASS_COLORS = ["#22d3ee", "#f97316", "#a855f7", "#facc15", "#4ade80", "#fb7185"];

const tintClassColorByConfidence = (hexColor, confidence) => {
  const safeConfidence = clamp01(confidence);
  const [r, g, b] = hexToRgb(hexColor);
  const mix = (channel) => Math.round(channel * safeConfidence + 255 * (1 - safeConfidence));
  return `rgb(${mix(r)}, ${mix(g)}, ${mix(b)})`;
};

const MIN_EPISODES = 1;
const MAX_EPISODES = 1000;

const buildOneHot = (label, classCount = 2) => {
  const safeCount = Math.max(2, classCount);
  const vector = new Array(safeCount).fill(0);
  const idx = Math.max(0, Math.min(safeCount - 1, Math.round(label)));
  vector[idx] = 1;
  return vector;
};

const decodeClassLabel = (target) => {
  if (Array.isArray(target) && target.length) {
    let maxIdx = 0;
    let maxValue = target[0];
    target.forEach((value, idx) => {
      if (value > maxValue) {
        maxValue = value;
        maxIdx = idx;
      }
    });
    return maxIdx;
  }
  if (typeof target === "number") {
    return target >= 0.5 ? 1 : 0;
  }
  return 0;
};

const hexToRgb = (hex) => {
  const normalized = hex.replace("#", "");
  const bigint = parseInt(normalized, 16);
  return [(bigint >> 16) & 255, (bigint >> 8) & 255, bigint & 255];
};

const HEATMAP_COLORS = HEATMAP_GRADIENT.map((hex) => hexToRgb(hex));

const sampleHeatmapColor = (value) => {
  const v = clamp01(value);
  const lastIndex = HEATMAP_COLORS.length - 1;
  if (lastIndex <= 0) {
    return "rgb(255,255,255)";
  }
  const scaled = v * lastIndex;
  const leftIndex = Math.floor(scaled);
  const rightIndex = Math.min(leftIndex + 1, lastIndex);
  const t = scaled - leftIndex;
  const left = HEATMAP_COLORS[leftIndex];
  const right = HEATMAP_COLORS[rightIndex];
  const interpolated = left.map((component, idx) => Math.round(component + t * (right[idx] - component)));
  return `rgb(${interpolated[0]}, ${interpolated[1]}, ${interpolated[2]})`;
};

const interpolateColor = (start, end, t) => {
  const clamped = clamp01(t);
  const [r1, g1, b1] = start;
  const [r2, g2, b2] = end;
  const r = Math.round(r1 + (r2 - r1) * clamped);
  const g = Math.round(g1 + (g2 - g1) * clamped);
  const b = Math.round(b1 + (b2 - b1) * clamped);
  return `rgb(${r}, ${g}, ${b})`;
};

const GRADCAM_STOPS = [
  { stop: 0.0, color: [37, 99, 235] },
  { stop: 0.2, color: [59, 130, 246] },
  { stop: 0.45, color: [191, 219, 254] },
  { stop: 0.5, color: [248, 250, 252] },
  { stop: 0.65, color: [253, 230, 138] },
  { stop: 0.8, color: [251, 146, 60] },
  { stop: 1.0, color: [239, 68, 68] },
];

const sampleDecisionSurfaceColor = (probability) => {
  const normalized = clamp01(probability);
  for (let idx = 0; idx < GRADCAM_STOPS.length - 1; idx += 1) {
    const left = GRADCAM_STOPS[idx];
    const right = GRADCAM_STOPS[idx + 1];
    if (normalized >= left.stop && normalized <= right.stop) {
      const span = right.stop - left.stop || 1;
      const localT = (normalized - left.stop) / span;
      return interpolateColor(left.color, right.color, localT);
    }
  }
  const first = GRADCAM_STOPS[0];
  const last = GRADCAM_STOPS[GRADCAM_STOPS.length - 1];
  return normalized < first.stop ? interpolateColor(first.color, first.color, 0) : interpolateColor(last.color, last.color, 0);
};

const sanitizeHeatmapValue = (value) => {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
};

const isTypedArray = (value) => typeof ArrayBuffer !== "undefined" && ArrayBuffer.isView && ArrayBuffer.isView(value);

const flattenHeatmapValues = (input) => {
  if (input === null || input === undefined) {
    return [];
  }
  if (Array.isArray(input)) {
    if (!input.length) {
      return [];
    }
    const flattened = [];
    input.forEach((entry) => {
      if (Array.isArray(entry)) {
        flattened.push(...flattenHeatmapValues(entry));
      } else if (isTypedArray(entry)) {
        flattened.push(
          ...Array.from(entry, (item) => sanitizeHeatmapValue(item))
        );
      } else {
        flattened.push(sanitizeHeatmapValue(entry));
      }
    });
    return flattened;
  }
  if (isTypedArray(input)) {
    return Array.from(input, (value) => sanitizeHeatmapValue(value));
  }
  if (typeof input === "object" && input !== null) {
    if (Array.isArray(input.data)) {
      return flattenHeatmapValues(input.data);
    }
    if (Array.isArray(input.values)) {
      return flattenHeatmapValues(input.values);
    }
  }
  if (typeof input === "number" || typeof input === "string") {
    return [sanitizeHeatmapValue(input)];
  }
  return [];
};

const normalizeHeatmapGrid = (frame) => {
  if (!frame) {
    return null;
  }
  const rows = Math.max(0, Number(frame.rows));
  const cols = Math.max(0, Number(frame.cols));
  if (!rows || !cols) {
    return null;
  }
  const flattened = flattenHeatmapValues(frame.values);
  const classValues = flattenHeatmapValues(frame.classMap ?? frame.classes ?? null);
  const totalCells = rows * cols;
  if (!flattened.length || flattened.length < totalCells) {
    return null;
  }
  let classMap = null;
  if (classValues.length >= totalCells) {
    classMap = classValues.slice(0, totalCells).map((value) => {
      const numeric = Number(value);
      if (!Number.isFinite(numeric)) return 0;
      return Math.max(0, Math.floor(numeric));
    });
  }
  return {
    rows,
    cols,
    values: flattened.slice(0, totalCells),
    classMap,
    valueRange: Array.isArray(frame.valueRange) ? frame.valueRange : null,
  };
};

const sigmoid = (value) => 1 / (1 + Math.exp(-value));

const clampEpisodes = (value) => {
  if (!Number.isFinite(value)) {
    return MIN_EPISODES;
  }
  return Math.min(MAX_EPISODES, Math.max(MIN_EPISODES, Math.round(value)));
};

const activationForward = {
  relu: (value) => Math.max(0, value),
  tanh: (value) => Math.tanh(value),
  linear: (value) => value,
  sigmoid,
};

const runLayerForward = (weights, biases, inputs, activation = "relu") => {
  const safeWeights = Array.isArray(weights) ? weights : [];
  const safeBiases = Array.isArray(biases) ? biases : [];
  const activationFn = activationForward[activation] ?? activationForward.relu;
  return safeWeights.map((row, rowIdx) => {
    const bias = safeBiases[rowIdx] ?? 0;
    const sum = row.reduce((acc, weight, colIdx) => acc + weight * (inputs[colIdx] ?? 0), bias);
    return activationFn(sum);
  });
};

const inferActivationForLayer = (layerMeta, layerSnapshot, index, totalLayers) => {
  if (layerSnapshot?.activation) {
    return layerSnapshot.activation;
  }
  if (index < layerMeta.length) {
    return layerMeta[index].activation;
  }
  return index === totalLayers - 1 ? "sigmoid" : "relu";
};

const buildDecisionSurfaceFromWeights = (networkLayers, layerMeta, gridSize = 40) => {
  if (!Array.isArray(networkLayers) || !networkLayers.length) {
    return null;
  }
  const axis = Array.from({ length: gridSize }, (_, idx) => -1 + (idx / (gridSize - 1)) * 2);
  const axisY = [...axis].reverse();
  const values = [];
  const classMap = [];
  const normalizedLayers = networkLayers.map((entry, idx) => {
    if (entry && typeof entry === "object" && "weights" in entry) {
      return {
        weights: entry.weights,
        biases: entry.biases,
        activation: inferActivationForLayer(layerMeta, entry, idx, networkLayers.length),
      };
    }
    return {
      weights: entry,
      biases: [],
      activation: inferActivationForLayer(layerMeta, null, idx, networkLayers.length),
    };
  });

  axisY.forEach((y) => {
    axis.forEach((x) => {
      let activations = [x, y];
      normalizedLayers.forEach((layer) => {
        activations = runLayerForward(layer.weights, layer.biases, activations, layer.activation);
      });
      const prob = clamp01(activations[0] ?? 0);
      values.push(prob);
      classMap.push(prob >= 0.5 ? 1 : 0);
    });
  });

  return {
    rows: gridSize,
    cols: gridSize,
    values,
    classMap,
  };
};

const resolveApiBaseUrl = () => {
  const fromEnv = import.meta.env.VITE_API_BASE_URL;
  if (fromEnv && typeof fromEnv === "string" && fromEnv.trim().length > 0) {
    return fromEnv.replace(/\/$/, "");
  }
  return "http://localhost:8000";
};

const defaultLayers = [
  { id: 1, neurons: 8, activation: "relu" },
  { id: 2, neurons: 4, activation: "tanh" },
];

const generateXorDataset = (count = 200) => {
  const samples = [];
  for (let i = 0; i < count; i += 1) {
    const x = Math.random() * 2 - 1;
    const y = Math.random() * 2 - 1;
    const label = x * y > 0 ? 1 : 0;
    samples.push({ input: [x, y], target: buildOneHot(label, 2) });
  }
  return samples;
};

const generateRingsDataset = (count = 200) => {
  const samples = [];
  for (let i = 0; i < count; i += 1) {
    const label = i % 2;
    const baseRadius = label === 0 ? 0.3 : 0.65;
    const radius = baseRadius + (Math.random() - 0.5) * 0.15;
    const angle = Math.random() * Math.PI * 2;
    const x = Math.cos(angle) * radius;
    const y = Math.sin(angle) * radius;
    samples.push({ input: [x, y], target: buildOneHot(label, 2) });
  }
  return samples;
};

const generateSpiralDataset = (count = 200) => {
  const samples = [];
  const half = Math.max(1, Math.floor(count / 2));
  for (let i = 0; i < count; i += 1) {
    const label = i < half ? 0 : 1;
    const idx = i % half;
    const progress = idx / half;
    const angle = progress * 3.5 * Math.PI + (label ? Math.PI : 0);
    const radius = progress * 0.9 + (Math.random() - 0.5) * 0.05;
    const x = Math.cos(angle) * radius + (Math.random() - 0.5) * 0.05;
    const y = Math.sin(angle) * radius + (Math.random() - 0.5) * 0.05;
    samples.push({ input: [x, y], target: buildOneHot(label, 2) });
  }
  return samples;
};

const generateMoonsDataset = (count = 200) => {
  const samples = [];
  const half = Math.max(1, Math.floor(count / 2));
  for (let i = 0; i < count; i += 1) {
    const label = i < half ? 0 : 1;
    const angle = Math.random() * Math.PI;
    const radius = 0.5 + Math.random() * 0.1;
    let x = Math.cos(angle) * radius;
    let y = Math.sin(angle) * radius;
    if (label === 1) {
      x = 1 - x + (Math.random() - 0.5) * 0.1;
      y = y - 0.5 + (Math.random() - 0.5) * 0.1;
    } else {
      x = x - 0.5 + (Math.random() - 0.5) * 0.1;
      y = y + (Math.random() - 0.5) * 0.1;
    }
    samples.push({ input: [x, y], target: buildOneHot(label, 2) });
  }
  return samples;
};

const generateGaussianBlobsDataset = (count = 200) => {
  const samples = [];
  const centers = [
    { x: -0.5, y: -0.3, label: 0 },
    { x: 0.6, y: 0.4, label: 1 },
  ];
  for (let i = 0; i < count; i += 1) {
    const center = centers[i % centers.length];
    const x = center.x + (Math.random() - 0.5) * 0.4;
    const y = center.y + (Math.random() - 0.5) * 0.4;
    samples.push({ input: [x, y], target: buildOneHot(center.label, 2) });
  }
  return samples;
};

const generateTriClusterDataset = (count = 240) => {
  const samples = [];
  const centers = [
    { x: -0.6, y: 0.4 },
    { x: 0.7, y: 0.5 },
    { x: 0.1, y: -0.7 },
  ];
  for (let i = 0; i < count; i += 1) {
    const label = i % centers.length;
    const center = centers[label];
    const x = center.x + (Math.random() - 0.5) * 0.35;
    const y = center.y + (Math.random() - 0.5) * 0.35;
    samples.push({ input: [x, y], target: buildOneHot(label, centers.length) });
  }
  return samples;
};

const DATASET_OPTIONS = [
  {
    id: "xor",
    label: "Checkerboard XOR",
    description: "Opposite quadrants share the same class.",
    generator: generateXorDataset,
    overlay: "grid",
    decisionFn: (x, y) => (x * y > 0 ? 1 : 0),
    classCount: 2,
  },
  {
    id: "rings",
    label: "Concentric rings",
    description: "Alternate rings of positives and negatives.",
    generator: generateRingsDataset,
    overlay: "rings",
    decisionFn: (x, y) => (Math.sqrt(x * x + y * y) > 0.5 ? 1 : 0),
    classCount: 2,
  },
  {
    id: "spiral",
    label: "Twin spiral",
    description: "Two intertwined spirals with light noise.",
    generator: generateSpiralDataset,
    overlay: "none",
    decisionFn: null,
    classCount: 2,
  },
  {
    id: "moons",
    label: "Offset moons",
    description: "Two interlocking crescents à la two-moons dataset.",
    generator: generateMoonsDataset,
    overlay: "none",
    decisionFn: (x, y) => (y > Math.sin(Math.PI * x) * 0.5 ? 1 : 0),
    classCount: 2,
  },
  {
    id: "blobs",
    label: "Gaussian blobs",
    description: "Two noisy Gaussian clusters you can linearly separate.",
    generator: generateGaussianBlobsDataset,
    overlay: "none",
    decisionFn: (x, y) => (x + y * 0.5 > 0 ? 1 : 0),
    classCount: 2,
  },
  {
    id: "tri-cluster",
    label: "Tri-cluster",
    description: "Three Gaussian islands for multi-class classification.",
    generator: generateTriClusterDataset,
    overlay: "none",
    decisionFn: null,
    classCount: 3,
  },
];

const DATASET_MAP = DATASET_OPTIONS.reduce((acc, option) => {
  acc[option.id] = option;
  return acc;
}, {});

const formatPercent = (value) => `${(value * 100).toFixed(1)}%`;

function LayerConfigurator({ layers, onLayerChange, onAddLayer, onRemoveLayer, onAdjustNeurons }) {
  return (
    <div className="demo-panel">
      <div className="demo-panel-header">
        <h3>Network structure</h3>
        <p>Build the topology you want to simulate.</p>
      </div>
      <div className="layer-list">
        {layers.map((layer, idx) => (
          <div key={layer.id} className="layer-item">
            <div className="layer-item-heading">
              <div className="layer-chip">L{idx + 1}</div>
              <div className="layer-heading-text">
                <span>Hidden layer</span>
                <strong>{layer.neurons} neurons</strong>
              </div>
              <span className="activation-pill">{ACTIVATION_LABELS[layer.activation] ?? layer.activation}</span>
              {layers.length > 1 ? (
                <button type="button" className="text-button remove-layer" onClick={() => onRemoveLayer(layer.id)}>
                  Remove
                </button>
              ) : null}
            </div>
            <div className="layer-fields">
              <label>
                Neurons
                <div className="step-input">
                  <button type="button" onClick={() => onAdjustNeurons(layer.id, -1)} aria-label="Decrease neurons">
                    −
                  </button>
                  <input
                    type="number"
                    min="1"
                    max="64"
                    value={layer.neurons}
                    onChange={(event) => onLayerChange(layer.id, "neurons", Number(event.target.value))}
                  />
                  <button type="button" onClick={() => onAdjustNeurons(layer.id, 1)} aria-label="Increase neurons">
                    +
                  </button>
                </div>
              </label>
              <label>
                Activation
                <div className="select-shell">
                  <select
                    value={layer.activation}
                    onChange={(event) => onLayerChange(layer.id, "activation", event.target.value)}
                  >
                    {ACTIVATIONS.map((option) => (
                      <option key={option.id} value={option.id}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                </div>
              </label>
            </div>
          </div>
        ))}
      </div>
      <button type="button" className="ghost-button" onClick={onAddLayer}>
        + Add hidden layer
      </button>
    </div>
  );
}

function MetricsChart({ data, label, color }) {
  const path = useMemo(() => {
    if (!data.length) return "";
    const maxValue = Math.max(...data);
    const minValue = Math.min(...data);
    const range = maxValue - minValue || 1;
    const points = data
      .map((value, idx) => {
        const x = (idx / Math.max(1, data.length - 1)) * 100;
        const y = 100 - ((value - minValue) / range) * 100;
        return `${x},${y}`;
      })
      .join(" ");
    return points;
  }, [data]);

  return (
    <div className="metric-chart">
      <div className="metric-chart-header">
        <span>{label}</span>
        <strong>
          {data.length ? data[data.length - 1].toFixed(3) : "—"}
        </strong>
      </div>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <polyline fill="none" stroke={color} strokeWidth="1.5" points={path} />
      </svg>
    </div>
  );
}

function WeightMatrix({ matrices, selectedLayer, onSelectLayer }) {
  if (!matrices.length) {
    return <p className="panel-empty">Run a simulation to populate weights.</p>;
  }
  const safeLayer = Math.min(selectedLayer, matrices.length - 1);
  const matrixEntry = matrices[safeLayer];
  const matrix = Array.isArray(matrixEntry?.weights) ? matrixEntry.weights : matrixEntry;
  if (!Array.isArray(matrix) || !matrix.length) {
    return <p className="panel-empty">Weights unavailable for this layer.</p>;
  }
  const flatValues = matrix.flat();
  const min = Math.min(...flatValues);
  const max = Math.max(...flatValues);
  const scale = max - min || 1;

  return (
    <div className="weights-card">
      <div className="weights-card-header">
        <div>
          <span>Layer</span>
          <select value={safeLayer} onChange={(event) => onSelectLayer(Number(event.target.value))}>
            {matrices.map((_, idx) => (
              <option key={`layer-${idx}`} value={idx}>
                Layer {idx + 1}
              </option>
            ))}
          </select>
        </div>
        <small>{matrix.length}×{matrix[0]?.length ?? 0}</small>
      </div>
      <div className="matrix-grid">
        {matrix.map((row, rowIdx) => (
          <div key={`row-${rowIdx}`} className="matrix-row">
            {row.map((value, colIdx) => {
              const t = (value - min) / scale;
              const color = sampleHeatmapColor(t);
              return (
                <span key={`cell-${rowIdx}-${colIdx}`} title={value.toFixed(3)} style={{ backgroundColor: color }} />
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

function SummaryCard({ label, value, sublabel }) {
  return (
    <div className="summary-card">
      <span>{label}</span>
      <strong>{value}</strong>
      {sublabel ? <small>{sublabel}</small> : null}
    </div>
  );
}

function TrainingTimeline({ metrics }) {
  const items = useMemo(() => {
    return metrics.loss
      .map((loss, idx) => ({
        episode: idx + 1,
        loss,
        accuracy: metrics.accuracy[idx] ?? null,
        delta: idx === 0 ? null : loss - metrics.loss[idx - 1],
      }))
      .slice(-6)
      .reverse();
  }, [metrics]);

  if (!items.length) {
    return <p className="panel-empty">Run a simulation to build a timeline.</p>;
  }

  return (
    <ul className="timeline-list">
      {items.map((item) => (
        <li key={`timeline-${item.episode}`}>
          <div className="timeline-main">
            <strong>Episode {item.episode}</strong>
            <span className={item.delta == null ? "delta-neutral" : item.delta <= 0 ? "delta-good" : "delta-bad"}>
              {item.delta == null ? "seed" : `${item.delta > 0 ? "+" : ""}${item.delta.toFixed(3)} Δ loss`}
            </span>
          </div>
          <div className="timeline-meta">
            <span>Loss {item.loss.toFixed(3)}</span>
            <span>
              Accuracy {item.accuracy != null ? formatPercent(item.accuracy) : "—"}
            </span>
          </div>
        </li>
      ))}
    </ul>
  );
}

function DatasetPreview({ dataset, title, description, variant, predictionFrame, onReseed, classCount = 2 }) {
  const scatter = useMemo(
    () =>
      dataset.map(({ input, target }) => ({
        x: ((input[0] + 1) / 2) * 100,
        y: (1 - (input[1] + 1) / 2) * 100,
        label: decodeClassLabel(target),
      })),
    [dataset]
  );

  const classCounts = useMemo(() => {
    const totals = Array.from({ length: Math.max(2, classCount) }, () => 0);
    scatter.forEach((point) => {
      if (typeof totals[point.label] === "number") {
        totals[point.label] += 1;
      }
    });
    return totals;
  }, [scatter, classCount]);

  const normalizedGrid = useMemo(() => normalizeHeatmapGrid(predictionFrame), [predictionFrame]);
  const hasPrediction = Boolean(normalizedGrid);
  const overlayElements = useMemo(() => {
    if (hasPrediction) {
      return null;
    }
    const mode = variant ?? "grid";
    if (mode === "grid") {
      const quadrants = [
        { x: 0, y: 0, className: "dataset-cell dataset-cell-positive" },
        { x: 50, y: 0, className: "dataset-cell dataset-cell-negative" },
        { x: 0, y: 50, className: "dataset-cell dataset-cell-negative" },
        { x: 50, y: 50, className: "dataset-cell dataset-cell-positive" },
      ];
      return quadrants.map((cell, idx) => (
        <rect key={`grid-${idx}`} x={cell.x} y={cell.y} width="50" height="50" className={cell.className} />
      ));
    }
    if (mode === "rings") {
      return (
        <>
          <circle cx="50" cy="50" r="28" className="dataset-ring-band dataset-ring-band-inner" />
          <circle cx="50" cy="50" r="46" className="dataset-ring-band dataset-ring-band-outer" />
        </>
      );
    }
    return null;
  }, [hasPrediction, variant]);

  const heatmapCells = useMemo(() => {
    if (!normalizedGrid) {
      return null;
    }
    const { rows, cols, values } = normalizedGrid;
    const cellWidth = 100 / cols;
    const cellHeight = 100 / rows;
    return values.map((rawValue, idx) => {
      const value = clamp01(rawValue);
      const row = Math.floor(idx / cols);
      const col = idx % cols;
      const x = col * cellWidth;
      const y = row * cellHeight;
      const predictedClass = Array.isArray(normalizedGrid.classMap) ? normalizedGrid.classMap[idx] : null;
      const fillColor =
        classCount > 2 && predictedClass != null
          ? tintClassColorByConfidence(CLASS_COLORS[predictedClass % CLASS_COLORS.length], value)
          : sampleDecisionSurfaceColor(value);
      return (
        <rect
          key={`heat-${idx}`}
          x={x}
          y={y}
          width={cellWidth + 0.6}
          height={cellHeight + 0.6}
          className="dataset-heatmap-cell"
          fill={fillColor}
        />
      );
    });
  }, [classCount, normalizedGrid]);

  const heatmapStats = useMemo(() => {
    if (!normalizedGrid) {
      return null;
    }
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    normalizedGrid.values.forEach((value) => {
      if (value < min) min = value;
      if (value > max) max = value;
    });
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      return null;
    }
    return { min, max };
  }, [normalizedGrid]);

  if (!scatter.length) {
    return null;
  }

  const viewBoxPadding = 8;
  const viewBoxSize = 100 + viewBoxPadding * 2;

  return (
    <div className="dataset-preview">
      <div className="dataset-preview-header">
        <div>
          <span>Dataset</span>
          <strong>{title}</strong>
          {description ? <small>{description}</small> : null}
        </div>
        <div className="dataset-preview-actions">
          <small className="dataset-sample-count">{scatter.length} samples</small>
          {onReseed ? (
            <button type="button" className="text-button dataset-reseed" onClick={onReseed}>
              Reseed
            </button>
          ) : null}
        </div>
      </div>
      <svg viewBox={`-${viewBoxPadding} -${viewBoxPadding} ${viewBoxSize} ${viewBoxSize}`} preserveAspectRatio="xMidYMid meet">
        <rect
          className="dataset-frame"
          x={-viewBoxPadding}
          y={-viewBoxPadding}
          width={viewBoxSize}
          height={viewBoxSize}
          rx="10"
          ry="10"
        />
        {heatmapCells ? <g className="dataset-heatmap" aria-label="Model predictions heatmap">{heatmapCells}</g> : null}
        {overlayElements}
        {scatter.map((point, idx) => (
          <circle
            key={`point-${idx}`}
            cx={point.x}
            cy={point.y}
            r={2.5}
            className="dataset-point"
            style={{ fill: CLASS_COLORS[point.label % CLASS_COLORS.length] }}
          />
        ))}
        <line x1="0" y1="50" x2="100" y2="50" className="dataset-axis" />
        <line x1="50" y1="0" x2="50" y2="100" className="dataset-axis" />
        <circle cx="50" cy="50" r="48" className="dataset-ring" />
      </svg>
      <div className="dataset-legend">
        {classCounts.map((count, idx) => (
          <span key={`class-count-${idx}`}>
            <span className="dot" style={{ background: CLASS_COLORS[idx % CLASS_COLORS.length] }} />
            {classCount === 2 ? (idx === 0 ? "Class 0" : "Class 1") : `Class ${idx + 1}`} {count}
          </span>
        ))}
        {normalizedGrid && classCount === 2 ? (
          <span className="heatmap-legend">
            <span>
              <span className="heatmap-chip heatmap-chip-negative" /> Class 0
            </span>
            <span>
              <span className="heatmap-chip heatmap-chip-neutral" /> Decision edge
            </span>
            <span>
              <span className="heatmap-chip heatmap-chip-positive" /> Class 1
            </span>
          </span>
        ) : null}
      </div>
      {normalizedGrid ? (
        <small className="heatmap-legend-hint">
          {classCount === 2
            ? "Network belief by location: blue ≈ confident class 0, gold ≈ confident class 1, pale ≈ unsure."
            : "Network belief by location: each tile is tinted by the predicted class color and brightness tracks confidence."}
          {heatmapStats ? (
            <span>
              {" "}
              Confidence window {formatPercent(heatmapStats.min)} → {formatPercent(heatmapStats.max)}
            </span>
          ) : null}
        </small>
      ) : null}
    </div>
  );
}

export default function DemoLab() {
  const [layers, setLayers] = useState(defaultLayers);
  const [episodes, setEpisodes] = useState(60);
  const [learningRate, setLearningRate] = useState(0.05);
  const [status, setStatus] = useState("idle");
  const [metrics, setMetrics] = useState({ loss: [], accuracy: [] });
  const [currentEpisode, setCurrentEpisode] = useState(0);
  const [weightFrames, setWeightFrames] = useState([]);
  const [selectedLayerIdx, setSelectedLayerIdx] = useState(0);
  const [datasetId, setDatasetId] = useState(DATASET_OPTIONS[0].id);
  const [datasetSeed, setDatasetSeed] = useState(0);
  const [predictionFrame, setPredictionFrame] = useState(null);
  const [heatmapFrames, setHeatmapFrames] = useState([]);
  const [heatmapFrameIdx, setHeatmapFrameIdx] = useState(0);
  const [labError, setLabError] = useState("");
  const [hasRunSimulation, setHasRunSimulation] = useState(false);
  const apiBaseUrl = useMemo(() => resolveApiBaseUrl(), []);
  const datasetMeta = DATASET_MAP[datasetId] ?? DATASET_OPTIONS[0];
  const datasetClassCount = datasetMeta.classCount ?? 2;
  const dataset = useMemo(() => {
    void datasetSeed;
    return datasetMeta.generator(200);
  }, [datasetMeta, datasetSeed]);

  const fallbackPredictionFrame = useMemo(() => {
    if (predictionFrame || typeof datasetMeta.decisionFn !== "function" || datasetClassCount !== 2) {
      return null;
    }
    void datasetSeed;
    const resolution = 40;
    const axis = Array.from({ length: resolution }, (_, idx) => -1 + (idx / (resolution - 1)) * 2);
    const reversedAxis = [...axis].reverse();
    const values = [];
    reversedAxis.forEach((y) => {
      axis.forEach((x) => {
        const probability = clamp01(Number(datasetMeta.decisionFn(x, y)) || 0);
        values.push(probability);
      });
    });
    return { rows: resolution, cols: resolution, values };
  }, [datasetClassCount, datasetMeta, datasetSeed, predictionFrame]);

  const previewPredictionFrame = predictionFrame ?? (hasRunSimulation ? fallbackPredictionFrame : null);
  const stopRef = useRef(false);
  const { theme, toggleTheme } = useThemeMode();
  const latestLoss = metrics.loss.length ? metrics.loss[metrics.loss.length - 1] : null;
  const latestAccuracy = metrics.accuracy.length ? metrics.accuracy[metrics.accuracy.length - 1] : null;
  const bestAccuracy = metrics.accuracy.length ? Math.max(...metrics.accuracy) : null;
  const hiddenNeuronTotal = layers.reduce((sum, layer) => sum + layer.neurons, 0);
  const datasetSummaryLabel = useMemo(() => {
    if (datasetClassCount === 2) {
      const positives = dataset.filter(({ target }) => decodeClassLabel(target) === 1).length;
      const negatives = Math.max(0, dataset.length - positives);
      return `${positives} positives • ${negatives} negatives`;
    }
    return `${datasetClassCount} classes`;
  }, [dataset, datasetClassCount]);

  const handleEpisodesChange = useCallback((nextValue) => {
    const numeric = Number(nextValue);
    if (!Number.isFinite(numeric)) return;
    setEpisodes(clampEpisodes(numeric));
  }, []);

  const handleLayerChange = (id, field, value) => {
    setLayers((prev) =>
      prev.map((layer) => {
        if (layer.id !== id) return layer;
        if (field === "neurons") {
          const clamped = Math.min(64, Math.max(1, Number(value) || 1));
          return { ...layer, neurons: clamped };
        }
        return { ...layer, [field]: value };
      })
    );
  };

  const handleAddLayer = () => {
    setLayers((prev) => [
      ...prev,
      { id: Date.now(), neurons: 4, activation: "relu" },
    ]);
  };

  const handleRemoveLayer = (id) => {
    setLayers((prev) => prev.filter((layer) => layer.id !== id));
  };

  const adjustLayerNeurons = useCallback((id, delta) => {
    setLayers((prev) =>
      prev.map((layer) => {
        if (layer.id !== id) return layer;
        const nextValue = Math.min(64, Math.max(1, layer.neurons + delta));
        return { ...layer, neurons: nextValue };
      })
    );
  }, []);

  const resetSimulation = useCallback(() => {
    stopRef.current = false;
    setMetrics({ loss: [], accuracy: [] });
    setCurrentEpisode(0);
    setWeightFrames([]);
    setSelectedLayerIdx(0);
    setStatus("idle");
    setLabError("");
    setPredictionFrame(null);
    setHeatmapFrames([]);
    setHeatmapFrameIdx(0);
    setHasRunSimulation(false);
  }, []);

  const handleReseedDataset = useCallback(() => {
    setDatasetSeed((prev) => prev + 1);
    resetSimulation();
  }, [resetSimulation]);

  useEffect(() => {
    resetSimulation();
  }, [datasetId, resetSimulation]);

  useEffect(() => {
    const explicitFrame = heatmapFrames[heatmapFrameIdx];
    if (explicitFrame) {
      setPredictionFrame(explicitFrame);
      return;
    }
    if (Array.isArray(weightFrames) && weightFrames.length) {
      const surface = buildDecisionSurfaceFromWeights(weightFrames, layers);
      if (surface) {
        setPredictionFrame(surface);
        return;
      }
    }
    setPredictionFrame(null);
  }, [heatmapFrameIdx, heatmapFrames, layers, weightFrames]);

  const runSimulation = useCallback(async () => {
    if (status === "running") return;
    resetSimulation();
    setStatus("running");
    setHasRunSimulation(true);
    stopRef.current = false;
    try {
      const payload = {
        layers: layers.map((layer) => ({ neurons: layer.neurons, activation: layer.activation })),
        episodes,
        learningRate,
        datasetId,
        dataset,
      };
      const response = await fetch(`${apiBaseUrl}/api/demo-lab/train`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        const message = await response.text();
        throw new Error(message || "Training request failed.");
      }
      const serverResult = await response.json();
      const lossSeries = serverResult?.metrics?.loss ?? [];
      const accuracySeries = serverResult?.metrics?.accuracy ?? [];
      const weightTimeline = serverResult?.weightTimeline ?? [];
      const predictionTimeline = serverResult?.predictionTimeline ?? [];
      if (predictionTimeline.length) {
        setHeatmapFrames(predictionTimeline);
        setHeatmapFrameIdx(0);
      }
      if (!lossSeries.length) {
        throw new Error("Backend returned no metrics.");
      }
      for (let episode = 0; episode < lossSeries.length; episode += 1) {
        if (stopRef.current) {
          setStatus("paused");
          return;
        }
        setMetrics({
          loss: lossSeries.slice(0, episode + 1),
          accuracy: accuracySeries.slice(0, episode + 1),
        });
        if (Array.isArray(weightTimeline[episode])) {
          setWeightFrames(weightTimeline[episode]);
        }
        if (predictionTimeline[episode]) {
          setHeatmapFrameIdx(episode);
        }
        setCurrentEpisode(episode + 1);
        // provide a subtle playback feel while we stream the server result
        await new Promise((resolve) => setTimeout(resolve, 30));
      }
      if (weightTimeline.length) {
        setWeightFrames(weightTimeline[weightTimeline.length - 1]);
      } else if (Array.isArray(serverResult?.weights)) {
        setWeightFrames(serverResult.weights);
      }
      if (!predictionTimeline.length && Array.isArray(serverResult?.weights)) {
        const surface = buildDecisionSurfaceFromWeights(serverResult.weights, layers);
        if (surface) {
          setPredictionFrame(surface);
        }
      } else if (predictionTimeline.length) {
        setHeatmapFrameIdx(predictionTimeline.length - 1);
      }
      setStatus("completed");
    } catch (error) {
      console.error("Unable to run simulation", error);
      setLabError(error.message ?? "Simulation failed.");
      setStatus("idle");
    } finally {
      stopRef.current = false;
    }
  }, [apiBaseUrl, dataset, datasetId, episodes, layers, learningRate, resetSimulation, status]);

  const stopSimulation = () => {
    stopRef.current = true;
  };

  const statusLabel = {
    idle: "Idle",
    running: "Training in progress",
    paused: "Paused",
    completed: "Completed",
  }[status];

  const progressPercent = episodes ? Math.round((currentEpisode / episodes) * 100) : 0;

  return (
    <div className={`demo-lab-shell theme-${theme}`}>
      <header className="demo-lab-header">
        <div>
          <span className="pill pill-ghost">Experimental lab</span>
          <h1>Play with training episodes</h1>
          <p>Build a quick MLP, run XY simulated episodes, and inspect live weight matrices.</p>
        </div>
        <div className="demo-header-actions">
          <button
            type="button"
            className="mode-switch-button"
            onClick={toggleTheme}
            aria-pressed={theme === "light"}
          >
            <span>{theme === "light" ? "Light" : "Dark"} mode</span>
            <small>Toggle</small>
          </button>
          <Link to="/" className="ghost-button">
            ← Back to visualizer
          </Link>
        </div>
      </header>

      <section className="demo-lab-summary">
        <SummaryCard
          label="Status"
          value={statusLabel}
          sublabel={progressPercent ? `${progressPercent}% complete` : "Awaiting run"}
        />
        <SummaryCard label="Episodes" value={`${currentEpisode}/${episodes}`} sublabel="current / target" />
        <SummaryCard
          label="Latest accuracy"
          value={latestAccuracy != null ? formatPercent(latestAccuracy) : "—"}
          sublabel={bestAccuracy != null ? `Peak ${formatPercent(bestAccuracy)}` : "Run to capture stats"}
        />
        <SummaryCard
          label="Hidden neurons"
          value={hiddenNeuronTotal}
          sublabel={`${layers.length} layer${layers.length !== 1 ? "s" : ""}`}
        />
      </section>

      <section className="demo-lab-layout">
        <div className="demo-column">
          <LayerConfigurator
            layers={layers}
            onLayerChange={handleLayerChange}
            onAddLayer={handleAddLayer}
            onRemoveLayer={handleRemoveLayer}
            onAdjustNeurons={adjustLayerNeurons}
          />

          <div className="demo-panel training-panel">
            <div className="demo-panel-header">
              <h3>Training controller</h3>
              <p>Dial in your run parameters, then kick off the simulation.</p>
            </div>
            <label className="control-field">
              <div className="control-label">
                <span>Episodes</span>
                <strong>{episodes}</strong>
              </div>
              <div className="control-input-row">
                <input
                  type="range"
                  min={MIN_EPISODES}
                  max={MAX_EPISODES}
                  value={episodes}
                  onChange={(event) => handleEpisodesChange(event.target.value)}
                />
                <input
                  type="number"
                  min={MIN_EPISODES}
                  max={MAX_EPISODES}
                  value={episodes}
                  onChange={(event) => handleEpisodesChange(event.target.value)}
                  aria-label="Episode count"
                />
              </div>
              <small className="control-hint">Supports up to {MAX_EPISODES} episodes per run.</small>
            </label>
            <label className="control-field">
              <div className="control-label">
                <span>Learning rate</span>
                <strong>{learningRate.toFixed(3)}</strong>
              </div>
              <input
                type="number"
                min="0.001"
                max="0.5"
                step="0.001"
                value={learningRate}
                onChange={(event) => setLearningRate(Number(event.target.value))}
              />
            </label>
            <label className="control-field">
              <div className="control-label">
                <span>Dataset</span>
                <strong>{datasetMeta.label}</strong>
              </div>
              <div className="select-shell">
                <select value={datasetId} onChange={(event) => setDatasetId(event.target.value)}>
                  {DATASET_OPTIONS.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </div>
            </label>
            <div className="training-badges">
              <span>{datasetMeta.label}</span>
              <span>{dataset.length} samples</span>
              <span>{datasetSummaryLabel}</span>
            </div>
            <div className="training-actions">
              <button type="button" className="primary-button" onClick={runSimulation} disabled={status === "running"}>
                {status === "running" ? "Running…" : "Run simulation"}
              </button>
              <button type="button" className="ghost-button" onClick={stopSimulation} disabled={status !== "running"}>
                Pause
              </button>
              <button type="button" className="text-button" onClick={resetSimulation}>
                Reset
              </button>
            </div>
            <div className="training-status">
              <div>
                <span>Status</span>
                <strong>{statusLabel}</strong>
              </div>
              <div className="progress-bar">
                <span style={{ width: `${progressPercent}%` }} />
              </div>
              <small>
                Episode {currentEpisode} / {episodes}
              </small>
            </div>
            {labError ? <p className="training-error">{labError}</p> : null}
          </div>
        </div>

        <div className="demo-column">
          <div className="demo-panel telemetry-panel">
            <div className="telemetry-header">
              <div>
                <h3>Training telemetry</h3>
                <p>Sparklines update at the end of every episode.</p>
              </div>
              <div className="telemetry-badges">
                <span>{bestAccuracy != null ? `Best ${formatPercent(bestAccuracy)}` : "Awaiting data"}</span>
                <span>{datasetMeta.label}</span>
              </div>
            </div>
            <div className="metrics-grid">
              <MetricsChart data={metrics.loss} label="Loss" color="#f97316" />
              <MetricsChart data={metrics.accuracy} label="Accuracy" color="#22d3ee" />
            </div>
            <div className="timeline-card">
              <h4>Recent episodes</h4>
              <TrainingTimeline metrics={metrics} />
            </div>
            <DatasetPreview
              dataset={dataset}
              title={datasetMeta.label}
              description={datasetMeta.description}
              variant={datasetMeta.overlay}
              predictionFrame={previewPredictionFrame}
              classCount={datasetMeta.classCount ?? 2}
              onReseed={handleReseedDataset}
            />
            {!previewPredictionFrame && !hasRunSimulation ? (
              <p className="panel-empty heatmap-placeholder">Run a simulation to render the belief heatmap.</p>
            ) : null}
            {heatmapFrames.length > 1 ? (
              <div className="heatmap-scrubber">
                <div className="heatmap-scrubber-label">
                  <span>Heatmap frame</span>
                  <strong>
                    Episode {Math.min(heatmapFrameIdx + 1, heatmapFrames.length)} / {heatmapFrames.length}
                  </strong>
                </div>
                <input
                  type="range"
                  min="0"
                  max={heatmapFrames.length - 1}
                  value={Math.min(heatmapFrameIdx, heatmapFrames.length - 1)}
                  onChange={(event) => setHeatmapFrameIdx(Number(event.target.value))}
                  disabled={status === "running"}
                />
              </div>
            ) : null}
          </div>

          <div className="demo-panel weights-panel">
            <div className="demo-panel-header">
              <h3>Weight matrix</h3>
              <p>Inspect the most recent weights per layer after each episode.</p>
            </div>
            <WeightMatrix
              matrices={weightFrames}
              selectedLayer={selectedLayerIdx}
              onSelectLayer={setSelectedLayerIdx}
            />
            <div className="metric-pills">
              <div>
                <span>Latest loss</span>
                <strong>{latestLoss != null ? latestLoss.toFixed(3) : "—"}</strong>
              </div>
              <div>
                <span>Latest accuracy</span>
                <strong>{latestAccuracy != null ? formatPercent(latestAccuracy) : "—"}</strong>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
