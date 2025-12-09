# Neural Brain 3D

Interactive 3D explorer that turns ONNX models into a layered neural network graph. Upload any ONNX file, and the app renders its structure—layers, ops, and weighted connections—in a stylized scene you can orbit, filter, and restyle in real time.

https://github.com/user-attachments/assets/placeholder

## Features

- **ONNX ingestion** – Drop in an ONNX model and the FastAPI backend extracts graph topology, parameters, and weight magnitudes.
- **Layer-aware layout** – Nodes are grouped by logical depth with floating animation, translucent layer planes, and configurable palettes.
- **Interactive controls** – Toggle nodes/edges, adjust thresholds, resize neurons, tweak glow opacity, and swap shader-inspired color schemes.
- **Dual visualizers** – Swap between the immersive 3D canvas and a Layer Flow map that summarizes each depth slice with gradients and activation stats.
- **Real-time stats** – Sidebar shows node/edge counts, parameter totals, and model metadata so you can keep context while flying through the graph.
- **Operator inspector** – Drill into any ONNX operator, view tensor shapes/dtypes, activation stats, and dense weight heatmaps (requires the ONNX graph to include `value_info` metadata for best results).
- **Demo data** – Optional synthetic graph generator for quick smoke tests without an ONNX file.
- **Demo Lab** – A sandbox at `/demo-lab` where you can assemble a small feed-forward network, run lightweight training episodes, and inspect loss/accuracy curves plus live weight matrices.

## Getting started

```bash
# 1) Backend – install deps & run FastAPI
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000

# 2) Frontend – install deps & run Vite dev server
npm install
npm run dev
```

The React app expects the API at `http://localhost:8000` by default. If you host FastAPI elsewhere, set `VITE_API_BASE_URL` before starting Vite:

```bash
VITE_API_BASE_URL=https://your-api-host.example.com npm run dev
```

## Usage

1. Start both backend and frontend.
2. In the sidebar, click **Upload ONNX model** and choose an `.onnx` file.
3. Choose between the **3D Neural Canvas** or the **Layer Flow Map** via the toggle above the stage to match your storytelling needs.
4. The scene fades in with layered neurons, animated weights, and live metadata.
5. Use the visualization controls to filter minimum weight, rescale nodes, toggle edges, or switch color palettes.
6. Need a quick preview? Hit **Load demo graph** to render a synthetic network.
7. Want to explore training dynamics? Visit **/demo-lab** (linked from the hero CTA) to experiment with the interactive builder/simulator.

## Tech stack

- **Frontend:** React 19, Vite, @react-three/fiber, @react-three/drei, axios.
- **Backend:** FastAPI, ONNX runtime utilities, NumPy for tensor stats.

## License

MIT
