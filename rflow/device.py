"""Unified device, precision, and compilation helpers across CPU, MPS, CUDA, and TorchTPU."""

from contextlib import nullcontext
import importlib
import torch


def _tpu_available() -> bool:
    """Return True if torch_tpu is installed and a TPU device can be initialized."""
    try:
        importlib.import_module("torch_tpu")
    except ImportError:
        return False
    try:
        _ = torch.empty(1, device="tpu")
        return True
    except Exception:
        return False


def get_device(requested: str = "auto") -> torch.device:
    """Resolve the target torch.device from an explicit name or automatic detection."""
    req = requested.lower()
    if req == "auto":
        if _tpu_available():
            return torch.device("tpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if req == "tpu":
        importlib.import_module("torch_tpu")
        return torch.device("tpu")

    return torch.device(req)


def get_dtype(dtype_name: str, device: torch.device | None = None) -> torch.dtype:
    """Map CLI dtype string to torch.dtype ('auto' picks bf16 on TPU/CUDA, fp32 on MPS/CPU)."""
    key = dtype_name.lower()
    if key == "auto":
        if device is not None and device.type in {"tpu", "cuda"}:
            return torch.bfloat16
        return torch.float32

    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from: auto, {sorted(mapping)}")
    return mapping[key]


def autocast_context(device: torch.device, dtype: torch.dtype):
    """Return an autocast context manager appropriate for the device and dtype."""
    if dtype == torch.float32:
        return nullcontext()
    if device.type in {"cpu", "cuda", "tpu"}:
        return torch.autocast(device_type=device.type, dtype=dtype)
    # MPS autocast support can vary by op; run explicit cast or fp32 safely.
    return nullcontext()


def maybe_compile(model: torch.nn.Module, device: torch.device, enabled: bool) -> torch.nn.Module:
    """Compile the model with the appropriate backend when requested."""
    if not enabled:
        return model
    if device.type == "tpu":
        return torch.compile(model, backend="tpu")
    return torch.compile(model)


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous accelerators before timing."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "tpu":
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()
        elif hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()
