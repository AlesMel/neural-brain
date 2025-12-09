# DroneControl ONNX sample

Use this guide when you want to preview the bundled `DroneControl.onnx` model without hunting down another checkpoint.

## Running the backend with conda

1. Activate your environment:
   ```bash
   conda activate stavebko-assistant
   ```
2. Install the project requirements (adds FastAPI, ONNX, python-multipart, etc.):
   ```bash
   pip install -r requirements.txt
   ```
3. Start the API:
   ```bash
   uvicorn app:app --reload --port 8000
   ```

## Loading the sample in the UI

1. Start the Vite dev server (or open the deployed build) so the frontend is reachable.
2. In the hero section, click **Load DroneControl sample**. The app calls `GET /api/graph/sample/drone`, which reads the bundled ONNX file from the backend folder and pipes the parsed graph to the canvas.
3. Use the visualization controls (node scale, link opacity, etc.) to tune density as needed.

## What to expect visually

- The parser converts **ONNX operators**, not individual neurons, into nodes. Dense layers such as a 32×32×32 stack therefore show up as a handful of `Gemm`/`Relu` nodes per layer instead of 32 circles each. This keeps the 3D scene lightweight, but it means the canvas is a high-level operations map, not a per-neuron scatter plot.
- The DroneControl model currently reports:
  - `opCount`: 27
  - `parameterCount`: 2,795
  - `layerCount`: 20 (input + ops + outputs)
  These numbers come straight from the parser run inside this repo (see `app.py`).
- If you need neuron-level detail, we’d need an additional expansion step (e.g., sampling Gemm weight matrices to synthesize per-unit nodes). That logic isn’t implemented yet but can be added as a follow-up.

## Troubleshooting

- **Button does nothing**: Ensure the backend is running on `http://localhost:8000` (or set `VITE_API_BASE_URL`) and that `DroneControl.onnx` sits next to `app.py`.
- **Form upload errors**: Install `python-multipart` (already in `requirements.txt` now). Without it, FastAPI refuses to register `/api/graph/onnx` and you’ll see an error on startup.
- **Still seeing the wrong shape**: Remember the visualization is operator-level. Compare with the `meta` card in the hero sidebar to verify inputs/outputs match your expectations.
