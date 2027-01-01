"""Compile modnet.onnx for the NPU of a Snapdragon X Elite, on an x64 Windows PC.

Needs Python with `onnxruntime-directml` 1.24.1 or newer, and the x64 files of the
NuGet package `Qualcomm.ML.OnnxRuntime.QNN` (runtimes/win-x64/native) in one folder.

    python compile_npu_model.py modnet.onnx <folder with the x64 files> npu/modnet.onnx
"""
import os
import sys
import tempfile

import onnxruntime as ort

PROVIDER = "QNNExecutionProvider"
model, libraries, output = (os.path.abspath(arg) for arg in sys.argv[1:4])

with tempfile.TemporaryDirectory() as folder:
    # The NPU needs fixed sizes. Basic optimization then removes the shape arithmetic.
    fixed = os.path.join(folder, "fixed.onnx")
    options = ort.SessionOptions()
    for name, size in {"batch_size": 1, "height": 512, "width": 512}.items():
        options.add_free_dimension_override_by_name(name, size)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = fixed
    ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    ort.register_execution_provider_library(PROVIDER, os.path.join(libraries, "onnxruntime_providers_qnn.dll"))
    devices = [device for device in ort.get_ep_devices() if device.ep_name == PROVIDER]
    options = ort.SessionOptions()
    for key, value in {
        # Fail instead of leaving part of the model to the CPU.
        "session.disable_cpu_ep_fallback": "1",
        "ep.context_enable": "1",
        "ep.context_embed_mode": "1",
        "ep.context_file_path": output,
    }.items():
        options.add_session_config_entry(key, value)
    options.add_provider_for_devices(devices[:1], {
        "backend_path": os.path.join(libraries, "QnnHtp.dll"),
        "soc_model": "60",  # Snapdragon X Elite
        "htp_arch": "73",
        "htp_graph_finalization_optimization_mode": "3",
        "enable_htp_prepare_only": "1",
    })
    os.makedirs(os.path.dirname(output), exist_ok=True)
    ort.InferenceSession(fixed, options)

print(f"Wrote {output} ({os.path.getsize(output) / 1e6:.1f} MB)")
