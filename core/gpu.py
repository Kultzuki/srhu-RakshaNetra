"""Device selection for PyTorch and Ultralytics."""

import sys


def model_device_name(value: str) -> str:
    if value in ("auto", "cpu", "mps", "cuda"):
        return value
    if isinstance(value, str) and value.startswith("cuda:"):
        index = value.removeprefix("cuda:")
        if index.isascii() and index.isdecimal():
            return f"cuda:{int(index)}"
    raise ValueError("model device must be auto, cpu, mps, cuda, or cuda:<index>")


def cuda_device_name(value: str) -> str:
    value = model_device_name(value)
    if value.startswith("cuda"):
        return value
    if value == "auto":
        return "cuda"
    raise ValueError("model device must be cuda, cuda:<index>, or auto (CUDA required)")


def require_cuda(value: str = "cuda") -> str:
    device = cuda_device_name(value)
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install CUDA-enabled PyTorch; see SETUP.md") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable: install GPU PyTorch and check the NVIDIA driver"
        )
    if ":" in device and int(device.split(":")[1]) >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device unavailable: {device}")
    return device


def resolve_model_device(value: str = "auto") -> str:
    device = model_device_name(value)
    if device == "auto" and sys.platform == "darwin":
        import torch

        return "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        return device
    if device == "mps":
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable: use a native macOS PyTorch build or --device cpu")
        return device
    return require_cuda(device)


def yolo_device(value: str) -> str:
    # Ultralytics validates explicit devices itself. Resolve auto here so it
    # uses the same backend as the ST-GCN++ model on this platform.
    device = model_device_name(value)
    return resolve_model_device(device) if device == "auto" else device
