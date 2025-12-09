import { Canvas, useThree } from "@react-three/fiber";
import { Billboard, Line, OrbitControls, Text } from "@react-three/drei";
import { Suspense, useEffect, useMemo, useRef, useState } from "react";

const COLOR_SCHEMES = {
  aurora: ["#0ea5e9", "#6366f1", "#a855f7", "#ec4899", "#f59e0b"],
  magma: ["#fb923c", "#f97316", "#dc2626", "#b91c1c", "#7f1d1d"],
  nebula: ["#22d3ee", "#38bdf8", "#818cf8", "#c084fc", "#f472b6"],
};

const clamp01 = (value) => Math.min(1, Math.max(0, value ?? 0));

const hexToRgb = (hex) => {
  const normalized = hex.replace("#", "");
  const bigint = parseInt(normalized, 16);
  return [
    (bigint >> 16) & 255,
    (bigint >> 8) & 255,
    bigint & 255,
  ];
};

const buildColorStops = (palette) => {
  const colors = palette ?? COLOR_SCHEMES.aurora;
  const maxIndex = colors.length - 1;
  return colors.map((color, index) => ({
    stop: index / Math.max(1, maxIndex),
    color: hexToRgb(color),
  }));
};

const heatColor = (value, stops) => {
  const v = clamp01(value);
  const palette = stops ?? buildColorStops();
  if (palette.length === 0) return "#ffffff";
  if (v === 1) {
    const last = palette[palette.length - 1].color;
    return `rgb(${last[0]}, ${last[1]}, ${last[2]})`;
  }

  const scaled = v * (palette.length - 1);
  const leftIndex = Math.floor(scaled);
  const rightIndex = Math.min(leftIndex + 1, palette.length - 1);
  const t = scaled - leftIndex;

  const left = palette[leftIndex].color;
  const right = palette[rightIndex].color;
  const color = left.map((component, idx) =>
    Math.round(component + t * (right[idx] - component))
  );

  return `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
};

const deriveLayerLayout = (nodes) => {
  if (!nodes.length) return { layoutNodes: [], layerPlanes: [], positionMap: new Map() };

  const layerBuckets = new Map();
  nodes.forEach((node) => {
    const layerIdx = Number.isFinite(node.layer) ? node.layer : 0;
    if (!layerBuckets.has(layerIdx)) layerBuckets.set(layerIdx, []);
    layerBuckets.get(layerIdx).push(node);
  });

  const sortedLayers = [...layerBuckets.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([layerIdx, bucket]) => [layerIdx, [...bucket].sort((a, b) => {
      const labelCompare = (a.label ?? a.opType ?? "").localeCompare(b.label ?? b.opType ?? "");
      if (labelCompare !== 0) return labelCompare;
      return (a.name ?? "").localeCompare(b.name ?? "");
    })]);

  const totalLayers = sortedLayers.length || 1;
  const layoutNodes = [];
  const layerPlanes = [];

  sortedLayers.forEach(([layerIdx, bucketNodes], idx) => {
    const normalized = totalLayers === 1 ? 0.5 : idx / (totalLayers - 1);
    const x = (normalized - 0.5) * 8.0;
    layerPlanes.push({ layerIdx, index: idx, x, count: bucketNodes.length });

    const spacingY = 0.55;
    const spacingZ = 0.18;
    const verticalCenter = (bucketNodes.length - 1) / 2;

    bucketNodes.forEach((node, nodeIdx) => {
      const y = (verticalCenter - nodeIdx) * spacingY;
      const z = ((nodeIdx % 3) - 1) * spacingZ;
      layoutNodes.push({
        ...node,
        layoutPosition: [x, y, z],
      });
    });
  });

  const positionMap = new Map(layoutNodes.map((node) => [node.id, node.layoutPosition]));
  return { layoutNodes, layerPlanes, positionMap };
};

const computeNodeRadius = (node, nodeSizeMultiplier) => {
  const activation = clamp01(node.activation);
  return (0.05 + activation * 0.16) * nodeSizeMultiplier;
};

const buildNeuronOffsets = (count, radius) => {
  const offsets = [];
  if (count < 1) return offsets;
  const clusterRadius = Math.max(0.01, radius * 0.5);
  const spacing = clusterRadius * 2.2;
  const columns = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / columns);
  for (let i = 0; i < count; i += 1) {
    const row = Math.floor(i / columns);
    const col = i % columns;
    const offsetY = (row - (rows - 1) / 2) * spacing;
    const offsetZ = (col - (columns - 1) / 2) * spacing * 0.65;
    offsets.push([0, offsetY, offsetZ]);
  }
  return offsets;
};

const addVectors = (a, b) => [
  (a?.[0] ?? 0) + (b?.[0] ?? 0),
  (a?.[1] ?? 0) + (b?.[1] ?? 0),
  (a?.[2] ?? 0) + (b?.[2] ?? 0),
];

function Nodes({
  nodes,
  colorStops,
  nodeSizeMultiplier,
  showNeuronDetail,
  neuronDetailCap,
  selectedNodeId,
}) {
  return nodes.map((node) => {
    const activation = clamp01(node.activation);
    const radius = computeNodeRadius(node, nodeSizeMultiplier);
    const glowColor = heatColor(activation, colorStops);
    const position = node.layoutPosition ?? [node.x, node.y, node.z];
    const neuronCount = Number(node.neuronCount ?? 0);
    const showCluster = showNeuronDetail && neuronCount > 1;
    const isSelected = selectedNodeId === node.id;

    const selectionRing = isSelected ? (
      <group key={`${node.id}-selection`}>
        <mesh>
          <sphereGeometry args={[radius * 2.4, 32, 32]} />
          <meshBasicMaterial color="#fde68a" transparent opacity={0.4} depthWrite={false} />
        </mesh>
        <mesh>
          <sphereGeometry args={[radius * 2.6, 16, 16]} />
          <meshBasicMaterial
            color="#fbbf24"
            transparent
            opacity={0.2}
            depthWrite={false}
            wireframe
          />
        </mesh>
      </group>
    ) : null;

    if (showCluster) {
      const capped = Math.min(neuronDetailCap, neuronCount);
      const offsets = buildNeuronOffsets(capped, radius);
      const clusterRadius = Math.max(0.01, radius * 0.5);
      const clones = offsets.map((offset, idx) => (
        <mesh key={`${node.id}-neuron-${idx}`} position={offset}>
          <sphereGeometry args={[clusterRadius, 24, 24]} />
          <meshStandardMaterial
            color={glowColor}
            emissive={glowColor}
            emissiveIntensity={0.9}
            roughness={0.3}
          />
        </mesh>
      ));
      return (
        <group key={`${node.id}-cluster`} position={position}>
          <mesh>
            <sphereGeometry args={[radius * 0.9, 24, 24]} />
            <meshPhysicalMaterial
              color={glowColor}
              emissive={glowColor}
              emissiveIntensity={isSelected ? 1.6 : 0.5}
              metalness={0.1}
              roughness={0.6}
              transparent
              opacity={0.25}
            />
          </mesh>
          {clones}
          {selectionRing}
        </group>
      );
    }

    return (
      <mesh key={node.id} position={position}>
        <sphereGeometry args={[radius, 32, 32]} />
        <meshPhysicalMaterial
          color={glowColor}
          emissive={glowColor}
            emissiveIntensity={(1 + activation * 1.2) * (isSelected ? 1.8 : 1)}
          metalness={0.25}
          roughness={0.15}
          transmission={0.35}
          thickness={0.55}
          clearcoat={0.9}
          clearcoatRoughness={0.1}
          iridescence={0.6}
          iridescenceIOR={1.2}
        />
        <mesh>
          <sphereGeometry args={[radius * 1.8, 16, 16]} />
          <meshBasicMaterial color={glowColor} transparent opacity={0.18} depthWrite={false} />
        </mesh>
        {selectionRing}
      </mesh>
    );
  });
}

function Links({ links, minWeight, colorStops, linkOpacity, positionMap }) {
  const filteredLinks = useMemo(
    () => links.filter((l) => l.weight >= minWeight),
    [links, minWeight]
  );

  return (
    <group>
      {filteredLinks.map((l, idx) => {
        const src = positionMap.get(l.source);
        const dst = positionMap.get(l.target);
        if (!src || !dst) return null;

        const w = clamp01(l.weight);
        const color = heatColor(w, colorStops);
        const opacity = (0.25 + 0.75 * w) * clamp01(linkOpacity);

        return (
          <Line
            key={`${l.source}-${l.target}-${idx}`}
            points={[src, dst]}
            lineWidth={1 + w}
            transparent
            opacity={opacity}
            color={color}
          />
        );
      })}
    </group>
  );
}

function NeuronLinks({ segments, colorStops }) {
  if (!segments.length) return null;
  return (
    <group>
      {segments.map((segment, idx) => {
        const weight = clamp01(segment.weight ?? 0.3);
        const color = heatColor(weight, colorStops);
        return (
          <Line
            key={`neuron-link-${idx}`}
            points={segment.points}
            color={color}
            transparent
            opacity={0.35 + weight * 0.4}
            lineWidth={0.4 + weight * 0.3}
          />
        );
      })}
    </group>
  );
}


const generateParticlePositions = (count) => {
  const total = Math.max(0, count);
  const pts = new Float32Array(total * 3);
  for (let i = 0; i < total; i += 1) {
    pts[i * 3] = (Math.random() - 0.5) * 14;
    pts[i * 3 + 1] = (Math.random() - 0.5) * 8;
    pts[i * 3 + 2] = -8 - Math.random() * 8;
  }
  return pts;
};

function ParticleField({ theme, count = 360 }) {
  const [positions, setPositions] = useState(() => generateParticlePositions(count));

  useEffect(() => {
    setPositions(generateParticlePositions(count));
  }, [count]);

  const color = theme === "light" ? "#94a3b8" : "#38bdf8";
  const opacity = theme === "light" ? 0.45 : 0.7;

  return (
    <points position={[0, 0, -6]} renderOrder={-8}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" array={positions} count={positions.length / 3} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial
        size={0.05}
        transparent
        opacity={opacity}
        color={color}
        sizeAttenuation
        depthWrite={false}
        depthTest
      />
    </points>
  );
}

function LayerPlanes({ layers, colorStops, showLabels, isLight }) {
  if (!layers.length) return null;
  return (
    <group>
      {layers.map((layer, idx) => {
  const layerAccent = heatColor(idx / Math.max(1, layers.length - 1), colorStops);
        return (
          <group key={`layer-${layer.layerIdx}`} position={[layer.x, 0, 0]}>
            {showLabels && (
              <Billboard position={[0, 2.5, 0.6]}>
                <mesh position={[0, 0, -0.05]}>
                  <planeGeometry args={[2.8, 1]} />
                  <meshBasicMaterial
                    color={isLight ? "#f8fafc" : "#020617"}
                    transparent
                    opacity={isLight ? 0.95 : 0.8}
                  />
                </mesh>
                <Text
                  position={[0, 0, 0.05]}
                  fontSize={0.28}
                  color={isLight ? "#0f172a" : "#f8fafc"}
                  anchorX="center"
                  anchorY="middle"
                  letterSpacing={0.02}
                  lineHeight={1.2}
                  outlineWidth={isLight ? 0.006 : 0.008}
                  outlineColor={layerAccent}
                  maxWidth={2.4}
                  overflowWrap="break-word"
                >
                  {`Layer ${idx + 1}\n${layer.count} nodes`}
                </Text>
              </Billboard>
            )}
          </group>
        );
      })}
    </group>
  );
}

function NetworkCluster({ children }) {
  return <group>{children}</group>;
}

function SceneContent({
  layoutNodes,
  links,
  minWeight,
  showNodes,
  showEdges,
  colorStops,
  nodeSizeMultiplier,
  linkOpacity,
  positionMap,
  layerPlanes,
  showLayerLabels,
  theme,
  showNeuronDetail,
  neuronDetailCap,
  selectedNodeId,
}) {
  const isLight = theme === "light";
  const backgroundColor = isLight ? "#f5f7fb" : "#01030b";
  const fogColor = isLight ? "#cfd8ef" : "#030617";
  const ambientColor = isLight ? "#1f2937" : "#f8fafc";
  const dirColor = isLight ? "#1d4ed8" : "#f0f9ff";
  const neuronLinkSegments = useMemo(() => {
    if (!showNeuronDetail || !links.length) return [];
    const nodeMap = new Map(layoutNodes.map((node) => [node.id, node]));
    const offsetCache = new Map();

    const getOffsets = (node, cap) => {
      const cacheKey = `${node.id}-${cap}`;
      if (offsetCache.has(cacheKey)) return offsetCache.get(cacheKey);
      const radius = computeNodeRadius(node, nodeSizeMultiplier);
      const capped = Math.min(cap, Number(node.neuronCount ?? 0));
      const offsets = buildNeuronOffsets(capped, radius);
      offsetCache.set(cacheKey, offsets);
      return offsets;
    };

    const segments = [];
    links.forEach((link) => {
      const srcNode = nodeMap.get(link.source);
      const dstNode = nodeMap.get(link.target);
      if (!srcNode || !dstNode) return;
      const srcCount = Math.min(neuronDetailCap, Number(srcNode.neuronCount ?? 0));
      const dstCount = Math.min(neuronDetailCap, Number(dstNode.neuronCount ?? 0));
      if (srcCount < 2 || dstCount < 2) return;

      const srcOffsets = getOffsets(srcNode, srcCount);
      const dstOffsets = getOffsets(dstNode, dstCount);
      if (!srcOffsets.length || !dstOffsets.length) return;

      const sampleCount = Math.min(32, srcOffsets.length, dstOffsets.length);
      for (let i = 0; i < sampleCount; i += 1) {
        const srcIdx = Math.floor((i / sampleCount) * srcOffsets.length);
        const dstIdx = Math.floor((i / sampleCount) * dstOffsets.length);
        segments.push({
          points: [
            addVectors(srcNode.layoutPosition, srcOffsets[srcIdx]),
            addVectors(dstNode.layoutPosition, dstOffsets[dstIdx]),
          ],
          weight: link.weight ?? 0.3,
        });
      }
    });

    return segments;
  }, [showNeuronDetail, links, layoutNodes, neuronDetailCap, nodeSizeMultiplier]);
  return (
    <>
      <color attach="background" args={[backgroundColor]} />
      <fog attach="fog" args={[fogColor, 10, 32]} />
      <ambientLight intensity={isLight ? 0.5 : 0.75} color={ambientColor} />
      <directionalLight position={[4, 6, 4]} intensity={isLight ? 0.9 : 1.2} color={dirColor} />
      <pointLight position={[-6, -4, -4]} intensity={0.55} color="#38bdf8" />
      <pointLight position={[0, 3, 6]} intensity={0.35} color={isLight ? "#fb7185" : "#f472b6"} />
  <ParticleField theme={theme} />

      <NetworkCluster>
        <LayerPlanes
          layers={layerPlanes}
          colorStops={colorStops}
          showLabels={showLayerLabels}
          isLight={isLight}
        />

        {showEdges && links.length > 0 && (
          <Links
            links={links}
            minWeight={minWeight}
            colorStops={colorStops}
            linkOpacity={linkOpacity}
            positionMap={positionMap}
          />
        )}

        {showNeuronDetail && showEdges && (
          <NeuronLinks segments={neuronLinkSegments} colorStops={colorStops} />
        )}

        {showNodes && layoutNodes.length > 0 && (
          <Nodes
            nodes={layoutNodes}
            colorStops={colorStops}
            nodeSizeMultiplier={nodeSizeMultiplier}
            showNeuronDetail={showNeuronDetail}
            neuronDetailCap={neuronDetailCap}
            selectedNodeId={selectedNodeId}
          />
        )}
      </NetworkCluster>

      <OrbitControls enablePan={false} maxDistance={16} minDistance={4} />
    </>
  );
}

function SnapshotBridge({ trigger, onCaptured }) {
  const { gl } = useThree();
  const lastTriggerRef = useRef(null);

  useEffect(() => {
    if (!trigger || trigger === lastTriggerRef.current) return;
    lastTriggerRef.current = trigger;
    requestAnimationFrame(() => {
      try {
        const dataUrl = gl.domElement.toDataURL("image/png");
        onCaptured?.(dataUrl, null);
      } catch (error) {
        console.error("Snapshot capture failed", error);
        onCaptured?.(null, error);
      }
    });
  }, [trigger, gl, onCaptured]);

  return null;
}

export default function BrainScene({
  graph,
  minWeight = 0.25,
  showNodes = true,
  showEdges = true,
  nodeSizeMultiplier = 1,
  linkOpacity = 1,
  colorScheme = "aurora",
  isLoading = false,
  showLayerLabels = true,
  theme = "dark",
  showNeuronDetail = false,
  neuronDetailCap = 48,
  selectedNodeId = null,
  snapshotTrigger = 0,
  onSnapshotCaptured = null,
}) {
  const nodes = useMemo(() => graph?.nodes ?? [], [graph]);
  const links = useMemo(() => graph?.links ?? [], [graph]);

  const colorStops = useMemo(
    () => buildColorStops(COLOR_SCHEMES[colorScheme] ?? COLOR_SCHEMES.aurora),
    [colorScheme]
  );

  const { layoutNodes, layerPlanes, positionMap } = useMemo(
    () => deriveLayerLayout(nodes),
    [nodes]
  );

  const cameraDistance = useMemo(() => {
    if (!layoutNodes.length) return 8;
    const furthest = layoutNodes.reduce((acc, node) => {
      const [x, y, z] = node.layoutPosition ?? [node.x, node.y, node.z];
      const distance = Math.hypot(x, y * 0.4, z);
      return Math.max(acc, distance);
    }, 0);
    return Math.min(15, Math.max(5, furthest + 4));
  }, [layoutNodes]);

  const hasNodes = layoutNodes.length > 0;
  const showOverlay = isLoading || !hasNodes;
  const overlayLabel = isLoading
    ? "Fetching graph data…"
    : "No graph data available. Reload to try again.";

  return (
    <div className="brain-canvas">
      {showOverlay && (
        <div className="overlay">
          <div className="spinner" />
          <span>{overlayLabel}</span>
        </div>
      )}

      <Canvas
        camera={{ position: [0, 0, cameraDistance], fov: 55 }}
        dpr={[1, 2]}
        gl={{ preserveDrawingBuffer: true }}
      >
        <Suspense fallback={null}>
          <SceneContent
            layoutNodes={layoutNodes}
            links={links}
            minWeight={minWeight}
            showNodes={showNodes}
            showEdges={showEdges}
            colorStops={colorStops}
            nodeSizeMultiplier={nodeSizeMultiplier}
            linkOpacity={linkOpacity}
            positionMap={positionMap}
            layerPlanes={layerPlanes}
            showLayerLabels={showLayerLabels}
            theme={theme}
            showNeuronDetail={showNeuronDetail}
            neuronDetailCap={neuronDetailCap}
            selectedNodeId={selectedNodeId}
          />
          <SnapshotBridge trigger={snapshotTrigger} onCaptured={onSnapshotCaptured} />
        </Suspense>
      </Canvas>
    </div>
  );
}
