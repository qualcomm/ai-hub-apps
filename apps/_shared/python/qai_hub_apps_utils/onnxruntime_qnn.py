# ---------------------------------------------------------------------
# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
"""Shared helpers for running ONNX models via the ONNX Runtime QNN Execution Provider.

Supports both onnxruntime-qnn release lines:

- ``>=2.0.0`` (plugin EP): a separate ``onnxruntime_qnn`` package registered
  into a plain ``onnxruntime`` install via ``register_execution_provider_library``
  / ``add_provider_for_devices``.
- ``<2.0.0`` (classic EP): ``onnxruntime-qnn`` *is* the ``onnxruntime`` package
  (a QNN-enabled build of it); ``QNNExecutionProvider`` is selected directly via
  the ``providers=`` argument.

Either way, the QNN backend libraries are bundled with the installed package, so
no external QAIRT SDK install is required.

Precompiled ``*.onnx`` exports (``runtime: precompiled_qnn_onnx``) apps embed a QAIRT/QNN
version at export time via their EPContext wrapper. The installed onnxruntime-qnn's bundled
 QNN backend must be at least that version to load them -- an older bundled backend fails with
``LoadCachedQnnContextFromBuffer`` error 5000/1000. Keep this package pinned to
a recent release if new exports start failing to load or pin qaihm_version for the app.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import onnxruntime as ort

try:
    import onnxruntime_qnn as qnn  # plugin EP (onnxruntime-qnn >= 2.0.0)
except ImportError:
    qnn = None  # classic EP (onnxruntime-qnn < 2.0.0): QNN is built into `ort` itself

# EP options mirroring qai_hub_models' aihub_defaults() for the QNN EP.
_QNN_PROVIDER_OPTIONS: dict[str, str] = {
    "enable_htp_fp16_precision": "1",
    "htp_performance_mode": "burst",
    "htp_graph_finalization_optimization_mode": "3",
    "offload_graph_io_quantization": "1",
}


@functools.cache
def _register_qnn_ep() -> None:
    """Register the plugin QNN EP library. Cached so it runs once per process."""
    ort.register_execution_provider_library(qnn.EP_NAME, qnn.get_library_path())


def _qnn_devices() -> list[ort.OrtEpDevice]:
    """Register the plugin QNN EP library (once per process) and return its devices."""
    _register_qnn_ep()
    return [d for d in ort.get_ep_devices() if d.ep_name == qnn.EP_NAME]


def open_qnn_session(model_path: str) -> ort.InferenceSession:
    """Open an ORT session for ``model_path`` on the QNN Execution Provider.

    Works for both a plain graph (compiled for the HTP on load) and an
    AI-Hub-exported EPContext wrapper around a precompiled QNN context binary
    (``runtime: precompiled_qnn_onnx`` apps) -- the QNN EP handles either
    directly, with no separate compile-and-cache step needed.

    Parameters
    ----------
    model_path
        Path to the ONNX model.

    Returns
    -------
    ort.InferenceSession
        An initialized ONNX Runtime session using the QNN Execution Provider,
        backed by the QNN backend bundled with the installed onnxruntime-qnn.
    """
    if os.environ.get("ORT_LOG_LEVEL"):
        ort.set_default_logger_severity(int(os.environ["ORT_LOG_LEVEL"]))

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if qnn is not None:
        # Plugin EP (onnxruntime-qnn >= 2.0.0).
        so.add_provider_for_devices(_qnn_devices(), _QNN_PROVIDER_OPTIONS)
        return ort.InferenceSession(model_path, sess_options=so)

    # Classic EP (onnxruntime-qnn < 2.0.0): QNN is selected directly, with the
    # bundled QnnHtp.dll resolved via the bare filename (no QAIRT path needed).
    return ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=["QNNExecutionProvider"],
        provider_options=[{**_QNN_PROVIDER_OPTIONS, "backend_path": "QnnHtp.dll"}],
    )


_ORT_TYPE_TO_NP_DTYPE: dict[str, type] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(uint16)": np.uint16,
    "tensor(uint8)": np.uint8,
}

# Boundary types that may carry quantized values, recovered from QDQ nodes.
_QUANTIZED_ORT_TYPES = {"tensor(uint8)", "tensor(uint16)"}


class OnnxQNNModel:
    """An ONNX model on the QNN Execution Provider, called like a function.

    ``model(*inputs)`` (graph input order) or ``model(**inputs)`` (by input name)
    runs the model on numpy arrays and returns the outputs keyed by output name;
    ``model.run`` is the same.
    Each input is cast to the graph's declared dtype. For AI-Hub-exported graphs
    whose uint8/uint16 boundary tensors are wrapped in DequantizeLinear (inputs) /
    QuantizeLinear (outputs) nodes, float inputs are quantized and outputs are
    dequantized to float32 with the scale/zero_point read from those nodes; apps
    with such models must list ``onnx`` in their requirements.txt. Integer
    tensors without those nodes are passed through as raw integers.

    Parameters
    ----------
    model_path
        Path to the ONNX model.
    """

    def __init__(self, model_path: str | os.PathLike[str]) -> None:
        model_path = os.fspath(model_path)
        self.session = open_qnn_session(model_path)
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        self.input_names = [i.name for i in inputs]
        self.input_dtypes = [_ORT_TYPE_TO_NP_DTYPE[i.type] for i in inputs]
        self.output_names = [o.name for o in outputs]
        self.input_qdq: dict[str, tuple[float, int]] = {}
        self.output_qdq: dict[str, tuple[float, int]] = {}
        if any(t.type in _QUANTIZED_ORT_TYPES for t in [*inputs, *outputs]):
            self.input_qdq, self.output_qdq = _extract_qdq_params(
                model_path, self.input_names, self.output_names
            )

    def __call__(
        self, *args: np.ndarray, **kwargs: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Run the model; see :meth:`run`.

        Parameters
        ----------
        *args
            Input arrays, one per graph input, in declared order.
        **kwargs
            Input arrays by graph input name, instead of ``args``.

        Returns
        -------
        dict[str, np.ndarray]
            Output arrays by graph output name, in declared order.
        """
        return self.run(*args, **kwargs)

    def run(self, *args: np.ndarray, **kwargs: np.ndarray) -> dict[str, np.ndarray]:
        """Run the model.

        Parameters
        ----------
        *args
            Input arrays, one per graph input, in declared order.
        **kwargs
            Input arrays by graph input name, instead of ``args``.

        Returns
        -------
        dict[str, np.ndarray]
            Output arrays by graph output name, in declared order.

        Raises
        ------
        ValueError
            If the inputs don't match the graph's inputs, or float data is passed
            to an integer input that has no quantization params.
        """
        if args and kwargs:
            raise ValueError("Pass inputs either positionally or by name, not both.")
        if args:
            if len(args) != len(self.input_names):
                raise ValueError(
                    f"Expected {len(self.input_names)} inputs {self.input_names}, "
                    f"got {len(args)} positional."
                )
            kwargs = dict(zip(self.input_names, args, strict=True))
        if set(kwargs) != set(self.input_names):
            raise ValueError(f"Expected inputs {self.input_names}, got {list(kwargs)}.")

        feed: dict[str, np.ndarray] = {}
        for name, dtype in zip(self.input_names, self.input_dtypes, strict=True):
            arg = kwargs[name]
            if name in self.input_qdq:
                scale, zero_point = self.input_qdq[name]
                q = np.rint(arg.astype(np.float64) / scale) + zero_point
                info = np.iinfo(dtype)
                feed[name] = np.clip(q, info.min, info.max).astype(dtype)
            else:
                if np.issubdtype(dtype, np.integer) and np.issubdtype(
                    arg.dtype, np.floating
                ):
                    raise ValueError(
                        f"Input '{name}' is {np.dtype(dtype).name} with no "
                        f"quantization params, but got a {arg.dtype} array; pass "
                        "integer data."
                    )
                feed[name] = arg.astype(dtype, copy=False)

        outputs = self.session.run(self.output_names, feed)

        results: dict[str, np.ndarray] = {}
        for name, out in zip(self.output_names, outputs, strict=True):
            if name in self.output_qdq:
                scale, zero_point = self.output_qdq[name]
                out = ((out.astype(np.int32) - zero_point) * scale).astype(np.float32)
            results[name] = out
        return results


def _extract_qdq_params(
    model_path: str, input_names: list[str], output_names: list[str]
) -> tuple[dict[str, tuple[float, int]], dict[str, tuple[float, int]]]:
    """Scan the graph for DequantizeLinear (on inputs) / QuantizeLinear (on outputs)
    nodes to recover each boundary tensor's (scale, zero_point).
    """
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as e:
        raise ImportError(
            f"{model_path} has quantized (uint8/uint16) inputs or outputs; reading "
            "their scale/zero_point needs the `onnx` package. Add `onnx` to your "
            "app's requirements.txt."
        ) from e

    graph = onnx.load(model_path, load_external_data=False).graph
    initializers = {
        init.name: numpy_helper.to_array(init) for init in graph.initializer
    }

    def qdq_params(node: onnx.NodeProto) -> tuple[float, int]:
        def initializer(tensor: str) -> np.ndarray:
            if tensor not in initializers:
                raise ValueError(
                    f"{model_path}: {node.op_type} node '{node.name}' reads "
                    f"'{tensor}', which is not a graph initializer; only "
                    "initializer scale/zero_point tensors are supported."
                )
            return initializers[tensor]

        scale = float(initializer(node.input[1]))
        has_zero_point = len(node.input) > 2 and node.input[2]
        zero_point = int(initializer(node.input[2])) if has_zero_point else 0
        return scale, zero_point

    input_qdq: dict[str, tuple[float, int]] = {}
    output_qdq: dict[str, tuple[float, int]] = {}
    for node in graph.node:
        if node.op_type == "DequantizeLinear" and node.input[0] in input_names:
            input_qdq[node.input[0]] = qdq_params(node)
        elif node.op_type == "QuantizeLinear" and node.output[0] in output_names:
            output_qdq[node.output[0]] = qdq_params(node)
    return input_qdq, output_qdq
