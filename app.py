# app.py
from __future__ import annotations

import random
from itertools import count
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Literal

import numpy as np
import onnx
from fastapi import File, HTTPException, FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from onnx import numpy_helper, mapping
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DRONE_SAMPLE_PATH = BASE_DIR / "DroneControl.onnx"

app = FastAPI()

# Allow local frontend dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LayerConfig(BaseModel):
    neurons: int = Field(ge=1, le=128)
    activation: Literal["relu", "tanh", "linear"] = "relu"


class DatasetSample(BaseModel):
    input: Tuple[float, float]
    target: List[float] = Field(..., min_items=1)


class TrainRequest(BaseModel):
    layers: List[LayerConfig] = Field(..., min_items=1)
    episodes: int = Field(ge=1, le=1000)
    learningRate: float = Field(gt=0, le=1)
    datasetId: str = "xor"
    dataset: List[DatasetSample] = Field(..., min_items=4)


@app.get("/api/graph")
def get_demo_graph():
    """Returns a synthetic demo graph for quick testing."""
    num_layers = 10
    neurons_per_layer = 32
    layer_spread_y = 1.6
    layer_spread_z = 1.1

    nodes = []
    layers = []
    node_ids = count()

    for li in range(num_layers):
        layer_nodes = []
        x = (li / (num_layers - 1) - 0.5) * 4.0

        for _ in range(neurons_per_layer):
            y = random.uniform(-layer_spread_y, layer_spread_y)
            z = random.uniform(-layer_spread_z, layer_spread_z)
            jitter_x = random.uniform(-0.25, 0.25)

            node = {
                "id": next(node_ids),
                "layer": li,
                "x": x + jitter_x,
                "y": y,
                "z": z,
                "activation": random.random(),
            }
            layer_nodes.append(node)
            nodes.append(node)

        layers.append(layer_nodes)

    links = []
    for li in range(num_layers - 1):
        src_layer = layers[li]
        dst_layer = layers[li + 1]

        for src in src_layer:
            for _ in range(random.randint(4, 8)):
                dst = random.choice(dst_layer)
                links.append(
                    {
                        "source": src["id"],
                        "target": dst["id"],
                        "weight": random.random(),
                    }
                )

    return {
        "nodes": [
            {
                "id": n["id"],
                "x": n["x"],
                "y": n["y"],
                "z": n["z"],
                "activation": n["activation"],
                "layer": n.get("layer"),
            }
            for n in nodes
        ],
        "links": links,
    }


@app.post("/api/graph/onnx")
async def upload_onnx_graph(file: UploadFile = File(...)):
    """Accept an ONNX model upload and convert it into a graph for visualization."""

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        model = onnx.load_model_from_string(payload)
    except Exception as exc:  # pragma: no cover - precise error not critical
        raise HTTPException(status_code=400, detail="Invalid ONNX file.") from exc

    graph, meta = build_graph_from_model(model, fallback_name=file.filename)
    return {"graph": graph, "meta": meta}


def describe_value_info(value_info) -> Dict[str, List[int]]:
    dims = []
    tensor_shape = value_info.type.tensor_type.shape
    for dim in tensor_shape.dim:
        if dim.dim_param:
            dims.append(-1)
        else:
            dims.append(int(dim.dim_value) if dim.dim_value > 0 else -1)

    elem_type = value_info.type.tensor_type.elem_type
    np_dtype = mapping.TENSOR_TYPE_TO_NP_TYPE.get(elem_type)
    if np_dtype is None:
        dtype_name = str(elem_type)
    elif hasattr(np_dtype, "__name__"):
        dtype_name = np_dtype.__name__
    else:
        dtype_name = str(np_dtype)
    return {"shape": dims, "dtype": dtype_name}


def summarize_array(array: np.ndarray, sample_size: int = 32) -> Dict:
    if array.size == 0:
        return {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "sparsity": 0.0,
            "sample": [],
            "norm": 0.0,
        }

    flat = array.reshape(-1)
    sample = flat[: sample_size].astype(float).tolist()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "median": float(np.median(array)),
        "sparsity": float(np.mean(np.isclose(array, 0))),
        "sample": sample,
        "norm": float(np.linalg.norm(array)),
    }


def build_heatmap_payload(array: np.ndarray, max_rows: int = 48, max_cols: int = 48) -> Optional[Dict]:
    if array.size == 0 or array.ndim < 2:
        return None

    matrix = array
    if matrix.ndim > 2:
        matrix = matrix.reshape(matrix.shape[0], -1)

    rows, cols = matrix.shape
    if rows == 0 or cols == 0:
        return None

    target_rows = min(rows, max_rows)
    target_cols = min(cols, max_cols)
    row_idx = np.linspace(0, rows - 1, target_rows, dtype=int)
    col_idx = np.linspace(0, cols - 1, target_cols, dtype=int)
    sampled = matrix[np.ix_(row_idx, col_idx)].astype(float)

    min_val = float(np.min(sampled))
    max_val = float(np.max(sampled))
    scale = max(max_val - min_val, 1e-9)
    normalized = ((sampled - min_val) / scale).tolist()

    return {
        "rows": target_rows,
        "cols": target_cols,
        "values": normalized,
        "valueRange": [min_val, max_val],
    }


def build_graph_from_model(
    model,
    fallback_name: Optional[str] = None,
    expand_dense: bool = False,
    max_neurons_per_layer: int = 128,
):
    graph = model.graph
    initializer_arrays = {
        tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer
    }
    initializer_names = set(initializer_arrays.keys())
    weight_norms = {
        name: float(np.abs(arr).mean()) for name, arr in initializer_arrays.items()
    }
    max_norm = max(weight_norms.values(), default=1.0)

    nodes: List[Dict] = []
    links: List[Dict] = []
    tensor_source: Dict[str, Dict] = {}
    value_info_map: Dict[str, Dict] = {}

    for info in list(graph.value_info) + list(graph.input) + list(graph.output):
        value_info_map[info.name] = describe_value_info(info)

    node_ids = count()

    def add_node(payload: Dict) -> Dict:
        payload["id"] = next(node_ids)
        payload.setdefault("activation", 0.4)
        nodes.append(payload)
        return payload

    for idx, input_info in enumerate(graph.input):
        if input_info.name in initializer_names:
            continue
        meta = describe_value_info(input_info)
        node = add_node(
            {
                "name": input_info.name,
                "label": "Input",
                "opType": "Input",
                "layer": 0,
                "activation": 0.35 + 0.05 * (idx % 3),
                "metadata": meta,
            }
        )
        tensor_source[input_info.name] = node

    for node in graph.node:
        parent_layers = [tensor_source[inp]["layer"] for inp in node.input if inp in tensor_source]
        layer = max(parent_layers) + 1 if parent_layers else 1

        weight_values = [weight_norms.get(inp, 0.0) for inp in node.input if inp in weight_norms]
        weight_peak = max(weight_values) if weight_values else 0.15
        activation = 0.35 + 0.5 * (weight_peak / max_norm if max_norm else weight_peak)
        activation = float(min(1.0, max(0.2, activation)))

        param_count = int(
            sum(initializer_arrays[inp].size for inp in node.input if inp in initializer_arrays)
        )

        display_name = node.name or (node.output[0] if node.output else node.op_type)

        neuron_count = None
        if node.op_type in {"Gemm", "MatMul"}:
            for inp in node.input:
                arr = initializer_arrays.get(inp)
                if arr is not None and arr.ndim == 2:
                    neuron_count = int(arr.shape[0])
                    break
        elif node.op_type == "Conv":
            for inp in node.input:
                arr = initializer_arrays.get(inp)
                if arr is not None and arr.ndim >= 3:
                    neuron_count = int(arr.shape[0])
                    break

        tensor_details = {"inputs": [], "outputs": [], "weights": []}

        def append_input_detail(tensor_name: str):
            detail = {"name": tensor_name, "role": "input"}
            meta = value_info_map.get(tensor_name)
            if meta:
                detail.update(meta)
            producer = tensor_source.get(tensor_name)
            if producer:
                detail["producer"] = producer.get("name") or producer.get("label")
                detail["layer"] = producer.get("layer")
            tensor_details["inputs"].append(detail)

        def append_output_detail(tensor_name: str):
            detail = {"name": tensor_name, "role": "output"}
            meta = value_info_map.get(tensor_name)
            if meta:
                detail.update(meta)
            tensor_details["outputs"].append(detail)

        def append_weight_detail(tensor_name: str, array: np.ndarray):
            tensor_name_lower = tensor_name.lower()
            is_bias = array.ndim == 1 or "bias" in tensor_name_lower
            detail = {"name": tensor_name, "role": "bias" if is_bias else "weight"}
            detail.update(summarize_array(array))
            heatmap = build_heatmap_payload(array)
            if heatmap:
                detail["heatmap"] = heatmap
            tensor_details["weights"].append(detail)

        for tensor_name in node.input:
            if tensor_name in initializer_arrays:
                append_weight_detail(tensor_name, initializer_arrays[tensor_name])
            else:
                append_input_detail(tensor_name)

        for tensor_name in node.output:
            append_output_detail(tensor_name)

        node_payload = {
            "name": display_name,
            "label": node.op_type,
            "opType": node.op_type,
            "layer": layer,
            "activation": activation,
            "params": param_count,
        }
        if neuron_count is not None:
            node_payload["neuronCount"] = int(neuron_count)
        if any(tensor_details.values()):
            node_payload["tensorDetails"] = tensor_details

        node_entry = add_node(node_payload)

        for inp in node.input:
            if inp not in tensor_source:
                continue
            src = tensor_source[inp]
            weight_value = weight_norms.get(inp, weight_peak)
            normalized_weight = float(weight_value / max_norm) if max_norm else 0.2
            links.append(
                {
                    "source": src["id"],
                    "target": node_entry["id"],
                    "weight": max(0.05, min(1.0, normalized_weight or 0.15)),
                    "tensor": inp,
                }
            )

        for out in node.output:
            tensor_source[out] = node_entry

    for output_info in graph.output:
        meta = describe_value_info(output_info)
        producer = tensor_source.get(output_info.name)
        if not producer:
            continue
        output_node = add_node(
            {
                "name": output_info.name,
                "label": "Output",
                "opType": "Output",
                "layer": producer["layer"] + 1,
                "activation": producer["activation"],
                "metadata": meta,
            }
        )
        links.append(
            {
                "source": producer["id"],
                "target": output_node["id"],
                "weight": 0.85,
                "tensor": output_info.name,
            }
        )

    highest_layer = max((node.get("layer", 0) for node in nodes), default=0)
    meta = {
        "modelName": graph.name or fallback_name or "ONNX model",
        "opCount": len(graph.node),
        "inputCount": len(graph.input),
        "outputCount": len(graph.output),
        "parameterCount": int(sum(arr.size for arr in initializer_arrays.values())),
        "layerCount": highest_layer + 1,
    }

    return {"nodes": nodes, "links": links}, meta


@app.get("/api/graph/sample/drone")
def get_drone_sample_graph():
    if not DRONE_SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="DroneControl.onnx not found on server.")

    try:
        model = onnx.load(str(DRONE_SAMPLE_PATH))
    except Exception as exc:  # pragma: no cover - dependent on file integrity
        raise HTTPException(status_code=500, detail="Unable to load sample ONNX model.") from exc

    graph, meta = build_graph_from_model(model, fallback_name="DroneControl.onnx")
    return {"graph": graph, "meta": meta}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(vector: np.ndarray) -> np.ndarray:
    shift = vector - np.max(vector)
    exp_values = np.exp(shift)
    total = np.sum(exp_values)
    if total <= 0:
        return np.ones_like(exp_values) / exp_values.size
    return exp_values / total


ACTIVATION_FUNCTIONS = {
    "relu": {
        "fn": lambda x: np.maximum(0, x),
        "derivative": lambda x: (x > 0).astype(np.float64),
    },
    "tanh": {
        "fn": np.tanh,
        "derivative": lambda x: 1.0 - np.tanh(x) ** 2,
    },
    "linear": {
        "fn": lambda x: x,
        "derivative": lambda x: np.ones_like(x),
    },
    "sigmoid": {
        "fn": sigmoid,
        "derivative": lambda x: sigmoid(x) * (1.0 - sigmoid(x)),
    },
    "softmax": {
        "fn": softmax,
        "derivative": lambda x: np.ones_like(x),  # handled explicitly during backprop
    },
}


def build_demo_network(
    layer_config: List[LayerConfig],
    input_dim: int = 2,
    output_dim: int = 1,
    output_activation: Optional[str] = None,
) -> List[Dict]:
    network: List[Dict] = []
    previous_size = input_dim
    architecture = [layer.dict() if isinstance(layer, LayerConfig) else layer for layer in layer_config]
    final_neurons = max(1, int(output_dim))
    final_activation = output_activation or ("sigmoid" if final_neurons == 1 else "softmax")
    architecture.append({"neurons": final_neurons, "activation": final_activation})

    for layer in architecture:
        neurons = int(layer.get("neurons", 1))
        activation = layer.get("activation", "relu")
        weight_scale = np.sqrt(2.0 / max(previous_size, 1))
        weights = np.random.normal(0, weight_scale, (neurons, previous_size)).astype(np.float64)
        biases = np.random.normal(0, 0.1, neurons).astype(np.float64)
        network.append({"weights": weights, "biases": biases, "activation": activation})
        previous_size = neurons

    return network


def forward_pass(network: List[Dict], inputs: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    activations = [inputs]
    zs: List[np.ndarray] = []
    current = inputs
    for layer in network:
        z = layer["weights"] @ current + layer["biases"]
        zs.append(z)
        activation_meta = ACTIVATION_FUNCTIONS[layer["activation"]]
        current = activation_meta["fn"](z)
        activations.append(current)
    return activations, zs


def backward_pass(network: List[Dict], activations: List[np.ndarray], zs: List[np.ndarray], target: np.ndarray) -> List[np.ndarray]:
    layer_count = len(network)
    deltas: List[np.ndarray] = [np.zeros_like(layer["biases"]) for layer in network]
    final_activation_name = network[-1]["activation"]
    if final_activation_name == "softmax":
        deltas[-1] = activations[-1] - target
    else:
        output_activation = ACTIVATION_FUNCTIONS[final_activation_name]
        deltas[-1] = (activations[-1] - target) * output_activation["derivative"](zs[-1])

    for idx in range(layer_count - 2, -1, -1):
        activation_meta = ACTIVATION_FUNCTIONS[network[idx]["activation"]]
        propagated = network[idx + 1]["weights"].T @ deltas[idx + 1]
        deltas[idx] = propagated * activation_meta["derivative"](zs[idx])

    return deltas


def apply_gradients(network: List[Dict], activations: List[np.ndarray], deltas: List[np.ndarray], learning_rate: float) -> None:
    for idx, layer in enumerate(network):
        prev_activation = activations[idx]
        layer["weights"] -= learning_rate * np.outer(deltas[idx], prev_activation)
        layer["biases"] -= learning_rate * deltas[idx]


def run_episode(network: List[Dict], dataset: List[Tuple[np.ndarray, np.ndarray]], learning_rate: float) -> Tuple[float, float]:
    loss_total = 0.0
    accuracy_total = 0.0
    epsilon = 1e-7
    for inputs, target in dataset:
        activations, zs = forward_pass(network, inputs)
        output_vector = activations[-1].reshape(-1)
        target_vector = target.reshape(-1)
        if output_vector.size == 1:
            prediction = float(np.clip(output_vector[0], epsilon, 1 - epsilon))
            label = float(target_vector[0])
            loss_total += -(label * np.log(prediction) + (1 - label) * np.log(1 - prediction))
            accuracy_total += 1.0 if (prediction >= 0.5) == (label >= 0.5) else 0.0
        else:
            probs = np.clip(output_vector, epsilon, None)
            probs /= np.sum(probs)
            loss_total += -float(np.sum(target_vector * np.log(np.clip(probs, epsilon, 1.0))))
            accuracy_total += 1.0 if int(np.argmax(probs)) == int(np.argmax(target_vector)) else 0.0
        deltas = backward_pass(network, activations, zs, target_vector)
        apply_gradients(network, activations, deltas, learning_rate)

    size = max(len(dataset), 1)
    return float(loss_total / size), float(accuracy_total / size)


def snapshot_network_state(network: List[Dict]) -> List[Dict[str, object]]:
    snapshot: List[Dict[str, object]] = []
    for layer in network:
        snapshot.append(
            {
                "weights": layer["weights"].astype(float).tolist(),
                "biases": layer["biases"].astype(float).tolist(),
                "activation": layer.get("activation", "relu"),
            }
        )
    return snapshot


def build_prediction_frame(
    network: List[Dict],
    axis_x: np.ndarray,
    axis_y: np.ndarray,
) -> Dict[str, object]:
    values: List[float] = []
    class_map: List[int] = []
    epsilon = 1e-7
    output_dim = network[-1]["weights"].shape[0] if network else 1
    for y in axis_y:
        for x in axis_x:
            inputs = np.asarray([x, y], dtype=np.float64)
            activations, _ = forward_pass(network, inputs)
            outputs = activations[-1].reshape(-1)
            if output_dim == 1 or outputs.size == 1:
                prediction = float(np.clip(outputs[0], epsilon, 1 - epsilon))
                predicted_class = 1 if prediction >= 0.5 else 0
            else:
                probs = np.clip(outputs, epsilon, None)
                probs /= np.sum(probs)
                predicted_class = int(np.argmax(probs))
                prediction = float(probs[predicted_class])
            values.append(prediction)
            class_map.append(predicted_class)
    return {
        "rows": int(axis_y.size),
        "cols": int(axis_x.size),
        "values": values,
        "classMap": class_map,
    }


def normalize_dataset(samples: List[DatasetSample]) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
    normalized: List[Tuple[np.ndarray, np.ndarray]] = []
    target_dim: Optional[int] = None
    for sample in samples:
        inputs = np.asarray(sample.input, dtype=np.float64)
        targets = np.asarray(sample.target, dtype=np.float64).reshape(-1)
        if inputs.shape != (2,):
            raise HTTPException(status_code=400, detail="Each input must contain exactly two values.")
        if targets.size == 0:
            raise HTTPException(status_code=400, detail="Targets must contain at least one value.")
        if target_dim is None:
            target_dim = targets.size
        elif targets.size != target_dim:
            raise HTTPException(status_code=400, detail="All targets must contain the same number of values.")
        normalized.append((inputs, targets))
    if target_dim is None:
        raise HTTPException(status_code=400, detail="Dataset payload cannot be empty.")
    return normalized, target_dim


def train_demo_lab_network(
    layer_config: List[LayerConfig],
    dataset: List[Tuple[np.ndarray, np.ndarray]],
    episodes: int,
    learning_rate: float,
    output_dim: Optional[int] = None,
) -> Dict:
    inferred_output_dim = (output_dim if output_dim is not None else (dataset[0][1].size if dataset else 1))
    resolved_output_dim = max(1, int(inferred_output_dim))
    network = build_demo_network(
        layer_config,
        output_dim=resolved_output_dim,
        output_activation="sigmoid" if resolved_output_dim == 1 else "softmax",
    )
    loss_history: List[float] = []
    accuracy_history: List[float] = []
    weight_timeline: List[List[Dict[str, object]]] = []
    prediction_timeline: List[Dict[str, object]] = []
    grid_size = 32
    axis_x = np.linspace(-1.0, 1.0, grid_size, dtype=np.float64)
    axis_y = axis_x[::-1]

    for _ in range(episodes):
        loss, accuracy = run_episode(network, dataset, learning_rate)
        loss_history.append(loss)
        accuracy_history.append(accuracy)
        weight_timeline.append(snapshot_network_state(network))
        prediction_timeline.append(build_prediction_frame(network, axis_x, axis_y))

    return {
        "metrics": {"loss": loss_history, "accuracy": accuracy_history},
        "weightTimeline": weight_timeline,
        "weights": weight_timeline[-1] if weight_timeline else [],
        "predictionTimeline": prediction_timeline,
    }


@app.post("/api/demo-lab/train")
def run_demo_lab_training(request: TrainRequest):
    if not request.dataset:
        raise HTTPException(status_code=400, detail="Dataset payload cannot be empty.")

    dataset, target_dim = normalize_dataset(request.dataset)
    result = train_demo_lab_network(
        request.layers,
        dataset,
        request.episodes,
        request.learningRate,
        output_dim=target_dim,
    )
    return result
