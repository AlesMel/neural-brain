// src/App.jsx
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import axios from "axios";
import BrainScene from "./BrainScene.jsx";
import LayerFlow from "./LayerFlow.jsx";
import { useThemeMode } from "./theme/useThemeMode.js";

const EMPTY_GRAPH = { nodes: [], links: [] };

const COLOR_SCHEMES = [
  {
    id: "aurora",
    label: "Aurora",
    description: "Iridescent blues & violets",
    swatch: ["#0ea5e9", "#6366f1", "#a855f7", "#ec4899"],
  },
  {
    id: "magma",
    label: "Magma",
    description: "Fiery oranges & reds",
    swatch: ["#fb923c", "#f97316", "#dc2626", "#991b1b"],
  },
  {
    id: "nebula",
    label: "Nebula",
    description: "Cool teals & pinks",
    swatch: ["#22d3ee", "#38bdf8", "#818cf8", "#f472b6"],
  },
];

const resolveApiBaseUrl = () => {
  const fromEnv = import.meta.env.VITE_API_BASE_URL;
  if (fromEnv && typeof fromEnv === "string" && fromEnv.trim().length > 0) {
    return fromEnv.replace(/\/$/, "");
  }
  return "http://localhost:8000";
};

const formatPercent = (value) => `${(value * 100).toFixed(0)}%`;
const formatNumber = (value) => new Intl.NumberFormat("en-US").format(value ?? 0);
const clamp01 = (value) => {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
};

const HEATMAP_GRADIENT = ["#0ea5e9", "#38bdf8", "#818cf8", "#f472b6", "#fb923c", "#facc15"];

const hexToRgb = (hex) => {
  const normalized = hex.replace("#", "");
  const bigint = parseInt(normalized, 16);
  return [
    (bigint >> 16) & 255,
    (bigint >> 8) & 255,
    bigint & 255,
  ];
};

const HEATMAP_COLORS = HEATMAP_GRADIENT.map((hex) => hexToRgb(hex));

const sampleHeatmapColor = (value) => {
  const v = clamp01(value);
  const lastIndex = HEATMAP_COLORS.length - 1;
  if (lastIndex <= 0) return [255, 255, 255];
  const scaled = v * lastIndex;
  const leftIndex = Math.floor(scaled);
  const rightIndex = Math.min(leftIndex + 1, lastIndex);
  const t = scaled - leftIndex;
  const left = HEATMAP_COLORS[leftIndex];
  const right = HEATMAP_COLORS[rightIndex];
  return left.map((component, idx) => Math.round(component + t * (right[idx] - component)));
};

const formatShape = (shape) => {
  if (!Array.isArray(shape) || !shape.length) return "Unknown";
  return shape.map((dim) => (dim === -1 ? "?" : dim)).join(" × ");
};

const formatStatValue = (value, digits = 3) => {
  if (!Number.isFinite(value)) return "—";
  const absValue = Math.abs(value);
  if (absValue !== 0 && (absValue < 0.001 || absValue >= 10000)) {
    return value.toExponential(2);
  }
  return value.toFixed(digits);
};

const parseDimValue = (value) => {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};

const gatherShapeBuckets = (node) => {
  const makeCollector = () => {
    const shapes = [];
    return {
      shapes,
      push(shape) {
        if (Array.isArray(shape) && shape.length) {
          shapes.push(shape);
        }
      },
    };
  };

  const outputs = makeCollector();
  const metadata = makeCollector();
  const inputs = makeCollector();
  const weights = makeCollector();

  const tensorDetails = node?.tensorDetails;
  if (tensorDetails) {
    if (Array.isArray(tensorDetails.outputs)) {
      tensorDetails.outputs.forEach((tensor) => outputs.push(tensor?.shape));
    }
    if (Array.isArray(tensorDetails.inputs)) {
      tensorDetails.inputs.forEach((tensor) => inputs.push(tensor?.shape));
    }
    if (Array.isArray(tensorDetails.weights)) {
      tensorDetails.weights.forEach((tensor) => weights.push(tensor?.shape));
    }
  }

  metadata.push(node?.metadata?.shape);
  metadata.push(node?.shape);
  metadata.push(node?.outputShape);

  return {
    outputs: outputs.shapes,
    metadata: metadata.shapes,
    inputs: inputs.shapes,
    weights: weights.shapes,
  };
};

const estimateTensorNeuronCount = (shape) => {
  if (!Array.isArray(shape) || !shape.length) return 0;
  const normalizedDims = shape
    .map((rawDim) => parseDimValue(rawDim))
    .filter((dim) => Number.isFinite(dim));
  if (!normalizedDims.length) return 0;

  let dimsToUse = normalizedDims.filter((dim) => dim > 0);
  if (dimsToUse.length > 1) {
    const [first, ...rest] = dimsToUse;
    if (first <= 1) {
      dimsToUse = rest;
    }
  }
  if (!dimsToUse.length) {
    dimsToUse = normalizedDims.filter((dim) => dim > 1);
  }
  if (!dimsToUse.length) return 0;
  return dimsToUse.reduce((acc, dim) => acc * dim, 1);
};

const estimateNodeNeuronCount = (node) => {
  if (!node) return 0;
  const explicit = Number(node.neuronCount);
  const isExplicitValid = Number.isFinite(explicit) && explicit > 0;
  const shapeBuckets = gatherShapeBuckets(node);
  const deriveFrom = (shapes) => {
    for (const shape of shapes) {
      const count = estimateTensorNeuronCount(shape);
      if (count > 0) return count;
    }
    return 0;
  };

  let derived =
    deriveFrom(shapeBuckets.outputs) ||
    deriveFrom(shapeBuckets.metadata) ||
    deriveFrom(shapeBuckets.inputs) ||
    deriveFrom(shapeBuckets.weights);

  if (derived > 0 && isExplicitValid) {
    return Math.max(explicit, derived);
  }
  if (derived > 0) {
    return derived;
  }
  return isExplicitValid ? explicit : 0;
};

export default function App() {
  const [graph, setGraph] = useState(EMPTY_GRAPH);
  const [modelMeta, setModelMeta] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);
  const [minWeight, setMinWeight] = useState(0.35);
  const [nodeSizeMultiplier, setNodeSizeMultiplier] = useState(1);
  const [linkOpacity, setLinkOpacity] = useState(0.85);
  const [showNodes, setShowNodes] = useState(true);
  const [showEdges, setShowEdges] = useState(true);
  const [showLayerLabels, setShowLayerLabels] = useState(false);
  const [showNeuronDetail, setShowNeuronDetail] = useState(true);
  const [neuronDetailCap, setNeuronDetailCap] = useState(48);
  const [colorScheme, setColorScheme] = useState(COLOR_SCHEMES[0].id);
  const [viewMode, setViewMode] = useState("3d");
  const [selectedNodeId, setSelectedNodeId] = useState(null);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isSnapshotting, setIsSnapshotting] = useState(false);
  const [snapshotTrigger, setSnapshotTrigger] = useState(0);

  const apiBaseUrl = useMemo(() => resolveApiBaseUrl(), []);
  const graphUploadEndpoint = `${apiBaseUrl}/api/graph/onnx`;
  const droneSampleEndpoint = `${apiBaseUrl}/api/graph/sample/drone`;

  useEffect(() => {
    setGraph(EMPTY_GRAPH);
    setModelMeta(null);
    setLastUpdated(null);
  }, []);

  const { theme, toggleTheme, setTheme } = useThemeMode();

  useEffect(() => {
    if (!graph.nodes.length) {
      setSelectedNodeId(null);
      return;
    }
    setSelectedNodeId((prev) => {
      if (prev && graph.nodes.some((node) => node.id === prev)) {
        return prev;
      }
      return graph.nodes[0].id;
    });
  }, [graph]);

  const requestSnapshot = useCallback(() => {
    setIsSnapshotting(true);
    setSnapshotTrigger((prev) => prev + 1);
  }, []);

  const handleSnapshotCaptured = useCallback(
    (dataUrl, error) => {
      setIsSnapshotting(false);
      if (!dataUrl || error) {
        setErrorMessage(error?.message ?? "Unable to capture snapshot.");
        return;
      }
      try {
        const link = document.createElement("a");
        link.href = dataUrl;
        const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
        link.download = `neural-graph-${timestamp}.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      } catch (err) {
        console.error("Snapshot download failed", err);
        setErrorMessage("Snapshot download failed.");
      }
    },
    []
  );

  const uploadOnnxModel = useCallback(
    async (file) => {
      if (!file) return;
      const formData = new FormData();
      formData.append("file", file, file.name);
      setIsLoading(true);
      setErrorMessage("");
      try {
        const { data } = await axios.post(graphUploadEndpoint, formData, {
          headers: { "Content-Type": "multipart/form-data" },
        });
        const responseGraph = data?.graph ?? EMPTY_GRAPH;
        setGraph(responseGraph);
        setModelMeta(
          data?.meta ?? {
            modelName: file.name,
            opCount: responseGraph?.nodes?.length ?? 0,
          }
        );
        setLastUpdated(new Date());
      } catch (err) {
        console.error("Failed to upload ONNX model", err);
        setGraph(EMPTY_GRAPH);
        setModelMeta(null);
        setErrorMessage(
          err?.response?.data?.detail ?? err?.message ?? "Unable to load ONNX model."
        );
      } finally {
        setIsLoading(false);
      }
    },
    [graphUploadEndpoint]
  );

  const handleFileSelection = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      uploadOnnxModel(file);
      event.target.value = "";
    }
  };

  const loadDroneSample = useCallback(async () => {
    setIsLoading(true);
    setErrorMessage("");
    try {
      const { data } = await axios.get(droneSampleEndpoint);
      const responseGraph = data?.graph ?? EMPTY_GRAPH;
      setGraph(responseGraph);
      setModelMeta(
        data?.meta ?? {
          modelName: "DroneControl.onnx",
          opCount: responseGraph?.nodes?.length ?? 0,
        }
      );
      setLastUpdated(new Date());
    } catch (err) {
      console.error("Failed to load DroneControl sample", err);
      setGraph(EMPTY_GRAPH);
      setModelMeta(null);
      setErrorMessage(
        err?.response?.data?.detail ?? err?.message ?? "Unable to load DroneControl sample."
      );
    } finally {
      setIsLoading(false);
    }
  }, [droneSampleEndpoint]);

  useEffect(() => {
    loadDroneSample();
  }, [loadDroneSample]);

  const nodeCount = graph.nodes.length;
  const linkCount = graph.links.length;
  const colorSchemeMeta = useMemo(
    () => COLOR_SCHEMES.find((scheme) => scheme.id === colorScheme) ?? COLOR_SCHEMES[0],
    [colorScheme]
  );

  const lastUpdatedLabel = lastUpdated
    ? lastUpdated.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : "—";

  const stageInsights = useMemo(() => {
    if (!graph.nodes.length) {
      return {
        layerStats: [],
        activationAvg: 0,
        activationMin: 0,
        activationMax: 0,
        linkAvgWeight: 0,
        totalNeuronCount: 0,
      };
    }

    const layerMap = new Map();
    let activationSum = 0;
    let activationMin = Number.POSITIVE_INFINITY;
    let activationMax = Number.NEGATIVE_INFINITY;
    let neuronSum = 0;

    graph.nodes.forEach((node) => {
      const layerIdx = Number.isFinite(node.layer) ? node.layer : 0;
      if (!layerMap.has(layerIdx)) {
        layerMap.set(layerIdx, { layerIdx, count: 0, neuronCount: 0 });
      }
      const layerEntry = layerMap.get(layerIdx);
      layerEntry.count += 1;
      const nodeNeurons = estimateNodeNeuronCount(node);
      layerEntry.neuronCount += nodeNeurons;
      neuronSum += nodeNeurons;

      const activation = clamp01(node.activation ?? 0.5);
      activationSum += activation;
      activationMin = Math.min(activationMin, activation);
      activationMax = Math.max(activationMax, activation);
    });

    const layerStats = [...layerMap.values()]
      .sort((a, b) => a.layerIdx - b.layerIdx)
      .map((entry) => ({
        ...entry,
        normalized: entry.count / Math.max(1, nodeCount),
        label: `L${entry.layerIdx + 1}`,
      }));

    let linkAvgWeight = 0;
    if (graph.links.length) {
      const totalWeight = graph.links.reduce((acc, link) => acc + (link.weight ?? 0), 0);
      linkAvgWeight = totalWeight / graph.links.length;
    }

    return {
      layerStats,
      activationAvg: activationSum / nodeCount,
      activationMin: Number.isFinite(activationMin) ? activationMin : 0,
      activationMax: Number.isFinite(activationMax) ? activationMax : 0,
      linkAvgWeight,
      totalNeuronCount: neuronSum > 0 ? neuronSum : nodeCount,
    };
  }, [graph, nodeCount]);

  const operatorTimeline = useMemo(() => {
    if (!graph.nodes.length) return [];
    return [...graph.nodes]
      .map((node) => ({
        id: node.id,
        layer: Number.isFinite(node.layer) ? node.layer : 0,
        label: node.label ?? node.opType ?? "Operator",
        name: node.name ?? node.label ?? node.opType ?? `Node-${node.id}`,
        params: node.params ?? 0,
        activation: clamp01(node.activation ?? 0.5),
        hasWeights: Array.isArray(node.tensorDetails?.weights) && node.tensorDetails.weights.length > 0,
      }))
      .sort((a, b) => a.layer - b.layer || a.label.localeCompare(b.label) || a.name.localeCompare(b.name));
  }, [graph.nodes]);

  const selectedNode = useMemo(
    () => graph.nodes.find((node) => node.id === selectedNodeId) ?? null,
    [graph.nodes, selectedNodeId]
  );

  const selectedTensorDetails = useMemo(() => {
    const details = selectedNode?.tensorDetails ?? {};
    const ensureArray = (value) => (Array.isArray(value) ? value : []);

    const normalizeStats = (tensor) => {
      if (!tensor) return null;
      const statsSource = tensor.stats ?? {};
      const mergedStats = {
        mean: statsSource.mean ?? tensor.mean ?? null,
        stdDev:
          statsSource.stdDev ??
          statsSource.std ??
          tensor.stdDev ??
          tensor.std ??
          null,
        min: statsSource.min ?? tensor.min ?? null,
        max: statsSource.max ?? tensor.max ?? null,
        median: statsSource.median ?? tensor.median ?? null,
        sparsity: statsSource.sparsity ?? tensor.sparsity ?? null,
        norm: statsSource.norm ?? tensor.norm ?? null,
      };
      const filtered = Object.fromEntries(
        Object.entries(mergedStats).filter(([, value]) => value !== undefined && value !== null)
      );
      return Object.keys(filtered).length ? filtered : null;
    };

    const normalizeWeights = ensureArray(details.weights).map((tensor) => ({
      ...tensor,
      role: tensor.role ?? "weight",
      stats: normalizeStats(tensor),
    }));

    return {
      inputs: ensureArray(details.inputs),
      outputs: ensureArray(details.outputs),
      weights: normalizeWeights,
    };
  }, [selectedNode]);

  return (
    <div className={`app-shell theme-${theme}`}>
      <section className="shader-hero">
        <div className="hero-content">
          <span className="pill hero-pill">Shader-grade ONNX viz</span>
          <h1>Design neural stories with cinematic shaders</h1>
          <p>
            Drop your ONNX checkpoints, orbit through the generated topology, and dial-in weights,
            density, and palettes like a GLSL landing page.
          </p>
          <div className="mode-switch">
            <button
              type="button"
              className="mode-switch-button"
              onClick={toggleTheme}
              aria-pressed={theme === "light"}
            >
              <span>{theme === "light" ? "Light" : "Dark"} mode</span>
              <small>Toggle</small>
            </button>
          </div>
          <div className="hero-cta">
            <label
              htmlFor="onnx-upload"
              className="dropzone hero-dropzone"
              data-loading={isLoading}
            >
              <span>
                {isLoading ? "Processing model…" : "Drag or click to import ONNX"}
                <small>All parsing happens locally. Files never leave your browser.</small>
              </span>
            </label>
            <input id="onnx-upload" type="file" accept=".onnx" onChange={handleFileSelection} hidden />
            <button
              type="button"
              className="ghost-button hero-button sample-button"
              onClick={loadDroneSample}
              disabled={isLoading}
            >
              {isLoading ? "Loading…" : "Load DroneControl sample"}
            </button>
            <Link className="ghost-button hero-button" to="/demo-lab">
              Open demo lab
            </Link>
          </div>
          <span className="hero-disclaimer">Shaders Landing vibes • Orbit ready • GPU friendly</span>
          {errorMessage && <p className="error hero-error">{errorMessage}</p>}
          <div className="hero-stat-grid">
            <div className="meta-card">
              <span>Nodes</span>
              <strong>{nodeCount}</strong>
            </div>
            <div className="meta-card">
              <span>Connections</span>
              <strong>{linkCount}</strong>
            </div>
            <div className="meta-card">
              <span>Layers</span>
              <strong>{modelMeta?.layerCount ?? "—"}</strong>
            </div>
          </div>
        </div>

        <div className="hero-sidecard">
          <div className="sidecard-header">
            <span>Active model</span>
            <strong>{modelMeta?.modelName ?? "No model loaded"}</strong>
          </div>
          <ul>
            <li>
              <span>Operators</span>
              <strong>{modelMeta?.opCount ?? "—"}</strong>
            </li>
            <li>
              <span>Parameters</span>
              <strong>{modelMeta ? formatNumber(modelMeta.parameterCount ?? 0) : "—"}</strong>
            </li>
            <li>
              <span>Inputs → Outputs</span>
              <strong>
                {modelMeta?.inputCount ?? "—"} → {modelMeta?.outputCount ?? "—"}
              </strong>
            </li>
            <li>
              <span>Last updated</span>
              <strong>{lastUpdatedLabel}</strong>
            </li>
          </ul>
          <div className="hero-timestamp">
            <span>Palette</span>
            <strong>{colorSchemeMeta.label}</strong>
          </div>
        </div>
      </section>

      <section className="shader-stage">
        <div className="view-controls">
          <div className="view-switch">
            <button
              type="button"
              className={viewMode === "3d" ? "view-pill active" : "view-pill"}
              onClick={() => setViewMode("3d")}
            >
              3D Neural Canvas
            </button>
            <button
              type="button"
              className={viewMode === "flow" ? "view-pill active" : "view-pill"}
              onClick={() => setViewMode("flow")}
            >
              Layer Flow Map
            </button>
          </div>
          <button
            type="button"
            className="snapshot-button"
            onClick={requestSnapshot}
            disabled={isSnapshotting || viewMode !== "3d" || !graph.nodes.length}
          >
            {isSnapshotting ? "Capturing…" : "Save snapshot"}
          </button>
        </div>
        <div className="stage-grid">
          <div className="stage-visual">
            <div className="stage-frame">
              {viewMode === "3d" ? (
                <>
                  <BrainScene
                    graph={graph}
                    minWeight={minWeight}
                    showNodes={showNodes}
                    showEdges={showEdges}
                    nodeSizeMultiplier={nodeSizeMultiplier}
                    linkOpacity={linkOpacity}
                    colorScheme={colorScheme}
                    isLoading={isLoading}
                    showLayerLabels={showLayerLabels}
                    theme={theme}
                    showNeuronDetail={showNeuronDetail}
                    neuronDetailCap={neuronDetailCap}
                    selectedNodeId={selectedNodeId}
                    snapshotTrigger={snapshotTrigger}
                    onSnapshotCaptured={handleSnapshotCaptured}
                  />
                  <div className="stage-caption">
                    <div>
                      <span>Node scale</span>
                      <strong>{nodeSizeMultiplier.toFixed(2)}×</strong>
                    </div>
                    <div>
                      <span>Link glow</span>
                      <strong>{formatPercent(linkOpacity)}</strong>
                    </div>
                    <div>
                      <span>Layer labels</span>
                      <strong>{showLayerLabels ? "Visible" : "Hidden"}</strong>
                    </div>
                  </div>
                </>
              ) : (
                <LayerFlow graph={graph} colorScheme={colorScheme} />
              )}
            </div>
          </div>

          <aside className="stage-panel">
            <div className="stage-panel-header">
              <span className="pill pill-ghost">Signal inspector</span>
              <h3>Layer density radar</h3>
              <p>Track live activations and connection weights as you orbit the scene.</p>
            </div>
            <div className="meta-card stage-meta-card">
              <div>
                <span>Total neurons</span>
                <strong>{formatNumber(stageInsights.totalNeuronCount)}</strong>
              </div>
              <div>
                <span>Connections</span>
                <strong>{formatNumber(linkCount)}</strong>
              </div>
            </div>
            <div className="stage-panel-grid">
              <div>
                <span>Avg activation</span>
                <strong>{formatPercent(stageInsights.activationAvg)}</strong>
              </div>
              <div>
                <span>Activation range</span>
                <strong>
                  {formatPercent(stageInsights.activationMin)} – {formatPercent(stageInsights.activationMax)}
                </strong>
              </div>
              <div>
                <span>Avg link weight</span>
                <strong>{stageInsights.linkAvgWeight.toFixed(2)}</strong>
              </div>
              <div>
                <span>Total nodes</span>
                <strong>{nodeCount}</strong>
              </div>
            </div>
            <div className="operator-panel">
              <div className="operator-panel-header">
                <span className="pill pill-ghost">Operator timeline</span>
                <p>Sorted ONNX ops so you can cross-check against Netron.</p>
              </div>
              {operatorTimeline.length ? (
                <div className="operator-list">
                  {operatorTimeline.map((op) => (
                    <button
                      type="button"
                      className={`operator-item ${selectedNodeId === op.id ? "selected" : ""} ${
                        op.hasWeights ? "has-weights" : ""
                      }`}
                      key={op.id}
                      onClick={() => setSelectedNodeId(op.id)}
                      aria-pressed={selectedNodeId === op.id}
                    >
                      <div className="operator-layer">L{op.layer + 1}</div>
                      <div className="operator-body">
                        <strong>{op.label}</strong>
                        <small>{op.name}</small>
                        <div className="operator-body-meta">
                          {op.params ? <span>{formatNumber(op.params)} params</span> : null}
                          {op.hasWeights ? <span className="operator-weight-pill">Weights</span> : null}
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              ) : (
                <p className="panel-empty">Load a model to inspect operator order.</p>
              )}
              <div className="operator-callout">
                <strong>Tip:</strong> Click an operator to pin it in the inspector and highlight it in the 3D scene.
              </div>
            </div>
          </aside>
        </div>
      </section>

      <section className="shader-grid">
        <div className="shader-grid-main">
          <article className="glass-card inspector-card">
            <div className="card-heading">
              <h3>Operator inspector</h3>
              <p>Tensor shapes, activations, and dense weight heatmaps.</p>
            </div>
            {selectedNode ? (
              <>
                <div className="inspector-summary-grid">
                  <div className="inspector-summary-card operator-card">
                    <span>Operator</span>
                    <strong>{selectedNode.label}</strong>
                    <small>{selectedNode.name}</small>
                  </div>
                  <div className="inspector-summary-card">
                    <span>Layer</span>
                    <strong>L{(selectedNode.layer ?? 0) + 1}</strong>
                    <small>
                      {selectedNode.params ? `${formatNumber(selectedNode.params)} params` : "—"}
                    </small>
                  </div>
                  <div className="inspector-summary-card">
                    <span>Activation</span>
                    <strong>{formatPercent(clamp01(selectedNode.activation ?? 0))}</strong>
                    <small>last computed</small>
                  </div>
                  <div className="inspector-summary-card">
                    <span>Neurons</span>
                    <strong>{selectedNode.neuronCount ?? "—"}</strong>
                    <small>estimated</small>
                  </div>
                </div>
                <TensorList
                  title="Inputs"
                  tensors={selectedTensorDetails.inputs}
                  emptyLabel="No upstream tensors detected."
                />
                <TensorList
                  title="Outputs"
                  tensors={selectedTensorDetails.outputs}
                  emptyLabel="No downstream tensors recorded."
                />
                <div className="tensor-section">
                  <div className="tensor-section-header">
                    <h4>Weights &amp; heatmaps</h4>
                    {selectedTensorDetails.weights.length ? (
                      <span>{selectedTensorDetails.weights.length}</span>
                    ) : null}
                  </div>
                  {selectedTensorDetails.weights.length ? (
                    <div className="weight-grid">
                      {selectedTensorDetails.weights.map((tensor, idx) => (
                        <WeightDetail key={tensor.name ?? `weight-${idx}`} tensor={tensor} />
                      ))}
                    </div>
                  ) : (
                    <p className="panel-empty">
                      This operator has no learnable weight tensors.
                    </p>
                  )}
                </div>
              </>
            ) : (
              <p className="panel-empty">
                Select an operator from the timeline to pin tensor stats here.
              </p>
            )}
          </article>

          <article className="glass-card controls-card">
            <div className="card-heading has-action">
              <div>
                <h3>Scene controls</h3>
                <p>Remix the shader vibe live.</p>
              </div>
              <button
                type="button"
                className="settings-gear"
                onClick={() => setIsSettingsOpen(true)}
                aria-label="Open settings"
              >
                ⚙️
              </button>
            </div>
            <div className="control-group">
              <label>
                Min. connection weight
                <span className="value">{minWeight.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={minWeight}
                onChange={(event) => setMinWeight(Number(event.target.value))}
              />
            </div>
            <div className="control-group">
              <label>
                Node scale
                <span className="value">{nodeSizeMultiplier.toFixed(2)}×</span>
              </label>
              <input
                type="range"
                min="0.6"
                max="1.6"
                step="0.05"
                value={nodeSizeMultiplier}
                onChange={(event) => setNodeSizeMultiplier(Number(event.target.value))}
              />
            </div>
            <div className="control-group">
              <label>
                Link glow opacity
                <span className="value">{formatPercent(linkOpacity)}</span>
              </label>
              <input
                type="range"
                min="0.2"
                max="1"
                step="0.05"
                value={linkOpacity}
                onChange={(event) => setLinkOpacity(Number(event.target.value))}
              />
            </div>
            <div className="control-group">
              <label>
                Max neurons per layer
                <span className="value">{neuronDetailCap}</span>
              </label>
              <input
                type="range"
                min="8"
                max="128"
                step="8"
                value={neuronDetailCap}
                onChange={(event) => setNeuronDetailCap(Number(event.target.value))}
                disabled={!showNeuronDetail}
              />
            </div>
            <div className="toggle-grid">
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={showNodes}
                  onChange={(event) => setShowNodes(event.target.checked)}
                />
                Show nodes
              </label>
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={showEdges}
                  onChange={(event) => setShowEdges(event.target.checked)}
                />
                Show edges
              </label>
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={showLayerLabels}
                  onChange={(event) => setShowLayerLabels(event.target.checked)}
                />
                Show layer labels
              </label>
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={showNeuronDetail}
                  onChange={(event) => setShowNeuronDetail(event.target.checked)}
                />
                Show neuron detail
              </label>
            </div>
          </article>
        </div>

        <div className="shader-grid-side">
          <article className="glass-card stats-card">
          <div className="card-heading">
            <h3>Model overview</h3>
            <span className="status-pill">{modelMeta?.modelName ?? "No model loaded"}</span>
          </div>
          <ul>
            <li>
              <span>Operators</span>
              <strong>{modelMeta?.opCount ?? "—"}</strong>
            </li>
            <li>
              <span>Parameters</span>
              <strong>{modelMeta ? formatNumber(modelMeta.parameterCount ?? 0) : "—"}</strong>
            </li>
            <li>
              <span>Inputs</span>
              <strong>{modelMeta?.inputCount ?? "—"}</strong>
            </li>
            <li>
              <span>Outputs</span>
              <strong>{modelMeta?.outputCount ?? "—"}</strong>
            </li>
            <li>
              <span>Last updated</span>
              <strong>{lastUpdatedLabel}</strong>
            </li>
          </ul>
        </article>

          <article className="glass-card palette-card">
          <div className="card-heading">
            <h3>Shader palettes</h3>
            <p>Blend gradients like a landing hero.</p>
          </div>
          <div className="color-options">
            {COLOR_SCHEMES.map((scheme) => (
              <button
                type="button"
                key={scheme.id}
                className={`color-pill ${colorScheme === scheme.id ? "active" : ""}`}
                onClick={() => setColorScheme(scheme.id)}
                aria-pressed={colorScheme === scheme.id}
              >
                <span
                  className="swatch"
                  style={{
                    background: `linear-gradient(90deg, ${scheme.swatch.join(", ")})`,
                  }}
                />
                <span>
                  <strong>{scheme.label}</strong>
                  <small>{scheme.description}</small>
                </span>
              </button>
            ))}
          </div>
          <p className="palette-hint">Currently: {colorSchemeMeta.label}</p>
        </article>
        </div>
      </section>

      <button
        type="button"
        className={`settings-drawer-overlay ${isSettingsOpen ? "open" : ""}`}
        onClick={() => setIsSettingsOpen(false)}
        aria-label="Close settings"
      />
      <aside className={`settings-drawer ${isSettingsOpen ? "open" : ""}`} aria-label="Settings panel">
        <div className="settings-drawer-header">
          <div>
            <span className="pill pill-ghost">Settings</span>
            <h3>Fine-tune the canvas</h3>
            <p>Light defaults, guide overlays, and inspector demos live here.</p>
          </div>
          <button type="button" className="drawer-close" onClick={() => setIsSettingsOpen(false)} aria-label="Close settings">
            ✕
          </button>
        </div>
        <div className="settings-grid">
          <article className="settings-card">
            <h4>Appearance</h4>
            <p>Switch the default vibe and palette.</p>
            <div className="settings-control">
              <label htmlFor="theme-select">Theme preset</label>
              <div className="select-shell">
                <select
                  id="theme-select"
                  value={theme}
                  onChange={(event) => setTheme(event.target.value)}
                >
                  <option value="light">Light (default)</option>
                  <option value="dark">Dark</option>
                </select>
              </div>
            </div>
            <div className="settings-control">
              <label htmlFor="color-select">Shader palette</label>
              <div className="select-shell">
                <select
                  id="color-select"
                  value={colorScheme}
                  onChange={(event) => setColorScheme(event.target.value)}
                >
                  {COLOR_SCHEMES.map((scheme) => (
                    <option key={scheme.id} value={scheme.id}>
                      {scheme.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </article>
          <article className="settings-card">
            <h4>Guides</h4>
            <p>Toggle helper overlays if the rectangles distract you.</p>
            <label className="toggle">
              <input
                type="checkbox"
                checked={showLayerLabels}
                onChange={(event) => setShowLayerLabels(event.target.checked)}
              />
              Show floating layer labels
            </label>
          </article>
        </div>
      </aside>
    </div>
  );
}

function WeightDetail({ tensor }) {
  const resolveStatValue = (key, aliases = []) => {
    if (tensor?.stats && tensor.stats[key] !== undefined && tensor.stats[key] !== null) {
      return tensor.stats[key];
    }
    if (tensor && tensor[key] !== undefined && tensor[key] !== null) {
      return tensor[key];
    }
    for (const alias of aliases) {
      if (tensor?.stats && tensor.stats[alias] !== undefined && tensor.stats[alias] !== null) {
        return tensor.stats[alias];
      }
      if (tensor && tensor[alias] !== undefined && tensor[alias] !== null) {
        return tensor[alias];
      }
    }
    return null;
  };

  const stats = [
    { label: "Mean", key: "mean" },
    { label: "Std dev", key: "stdDev", aliases: ["std", "stddev", "stdev"] },
    { label: "Min", key: "min" },
    { label: "Max", key: "max" },
    { label: "Median", key: "median" },
    {
      label: "Sparsity",
      key: "sparsity",
      formatter: (value) => (Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—"),
    },
    { label: "Norm", key: "norm" },
  ]
    .map(({ label, key, aliases = [], formatter }) => {
      const rawValue = resolveStatValue(key, aliases);
      if (rawValue === null || rawValue === undefined) {
        return null;
      }
      const display = formatter ? formatter(rawValue) : formatStatValue(rawValue);
      if (!display || display === "—") {
        return null;
      }
      return { label, value: display };
    })
    .filter(Boolean);

  const sampleValues = useMemo(() => {
    if (Array.isArray(tensor.sample)) return tensor.sample;
    if (Array.isArray(tensor.samples)) return tensor.samples;
    if (Array.isArray(tensor.preview)) return tensor.preview;
    return [];
  }, [tensor]);

  const sampleChunks = useMemo(() => {
    if (!sampleValues.length) return [];
    const chunkSize = 4;
    const output = [];
    for (let i = 0; i < sampleValues.length; i += chunkSize) {
      output.push(sampleValues.slice(i, i + chunkSize));
    }
    return output;
  }, [sampleValues]);

  if (!tensor) return null;

  return (
    <div className="weight-card">
      <div className="weight-card-header">
        <div>
          <strong>{tensor.name ?? "Weight"}</strong>
          <div className="weight-meta-line">
            {tensor.role ? <span className="weight-role-pill">{tensor.role}</span> : null}
            {tensor.dtype ? <small>{tensor.dtype}</small> : null}
          </div>
        </div>
        {Array.isArray(tensor.shape) && tensor.shape.length ? (
          <span>{formatShape(tensor.shape)}</span>
        ) : null}
      </div>
      {stats.length ? (
        <div className="weight-stats-grid">
          {stats.map((stat) => (
            <div key={`${tensor.name ?? "weight"}-${stat.label}`}>
              <span>{stat.label}</span>
              <strong>{stat.value}</strong>
            </div>
          ))}
        </div>
      ) : (
        <p className="panel-empty">No tensor stats available.</p>
      )}
      {sampleChunks.length ? (
        <div className="weight-values-block">
          <div className="weight-values-grid">
            {sampleChunks.map((chunk, rowIdx) => (
              <div key={`sample-row-${tensor.name ?? "weight"}-${rowIdx}`}>
                {chunk.map((value, colIdx) => (
                  <span key={`sample-${rowIdx}-${colIdx}`}>
                    {formatStatValue(typeof value === "number" ? value : Number(value), 4)}
                  </span>
                ))}
              </div>
            ))}
          </div>
          <small className="weight-values-hint">
            Showing first {sampleValues.length} values from the ONNX tensor
          </small>
        </div>
      ) : null}
      {tensor.heatmap ? (
        <div className="weight-heatmap-block">
          <WeightHeatmap heatmap={tensor.heatmap} />
          {Array.isArray(tensor.heatmap.valueRange) ? (
            <small>
              Range {formatStatValue(tensor.heatmap.valueRange[0])} → {formatStatValue(tensor.heatmap.valueRange[1])}
            </small>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function WeightHeatmap({ heatmap }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !heatmap || !Array.isArray(heatmap.values)) return;

    const rows = heatmap.rows ?? heatmap.values.length;
    const cols = heatmap.cols ?? (heatmap.values[0]?.length ?? 0);
    if (!rows || !cols) return;

    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const imageData = ctx.createImageData(cols, rows);
    for (let y = 0; y < rows; y += 1) {
      const row = heatmap.values[y] ?? [];
      for (let x = 0; x < cols; x += 1) {
        const idx = (y * cols + x) * 4;
        const color = sampleHeatmapColor(row[x] ?? 0);
        imageData.data[idx] = color[0];
        imageData.data[idx + 1] = color[1];
        imageData.data[idx + 2] = color[2];
        imageData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imageData, 0, 0);
  }, [heatmap]);

  if (!heatmap) return null;
  return (
    <div className="heatmap-shell">
      <canvas ref={canvasRef} className="heatmap-canvas" aria-label="Dense weight heatmap" />
    </div>
  );
}

function TensorList({ title, tensors, emptyLabel = "No tensors recorded." }) {
  const safeTensors = Array.isArray(tensors) ? tensors : [];
  const count = safeTensors.length;

  if (!count) {
    return (
      <div className="tensor-section">
        <div className="tensor-section-header">
          <h4>{title}</h4>
          <span>0</span>
        </div>
        <p className="panel-empty">{emptyLabel}</p>
      </div>
    );
  }

  return (
    <div className="tensor-section">
      <div className="tensor-section-header">
        <h4>{title}</h4>
        <span>{count}</span>
      </div>
      <div className="tensor-grid">
        {safeTensors.map((tensor, idx) => {
          const metaParts = [];
          if (tensor.role && !["input", "output"].includes(tensor.role)) {
            metaParts.push(tensor.role.charAt(0).toUpperCase() + tensor.role.slice(1));
          }
          if (Array.isArray(tensor.shape) && tensor.shape.length) {
            metaParts.push(formatShape(tensor.shape));
          }
          if (Number.isFinite(tensor.layer)) {
            metaParts.push(`L${(tensor.layer ?? 0) + 1}`);
          }
          if (tensor.producer) {
            metaParts.push(`via ${tensor.producer}`);
          }
          return (
            <div className="tensor-chip" key={tensor.name ?? `${title}-${idx}`}>
              <span>{tensor.name ?? `Tensor ${idx + 1}`}</span>
              <small>
                {[tensor.dtype ?? "—", ...metaParts].filter(Boolean).join(" • ")}
              </small>
            </div>
          );
        })}
      </div>
    </div>
  );
}
