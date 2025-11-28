"""Device management utilities"""

import torch
from typing import Union


def get_device(device: Union[str, None] = None) -> torch.device:
    """
    Get the appropriate device for training

    Args:
        device: Requested device ('cuda', 'cpu', 'mps', or None for auto)

    Returns:
        torch.device object
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            try:
                # Check if CUDA actually works
                torch.cuda.get_device_name(0)
                device = "cuda"
            except (RuntimeError, AssertionError):
                print("CUDA reported available but failed to initialize. Falling back to CPU.")
                device = "cpu"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # If user explicitly requested cuda, check if it works
    if device == "cuda":
        try:
            torch.cuda.get_device_name(0)
        except (RuntimeError, AssertionError):
            print("CUDA not available or no driver found. Falling back to CPU.")
            device = "cpu"

    device_obj = torch.device(device)

    print(f"Using device: {device_obj}")
    if device_obj.type == "cuda":
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"Available GPUs: {torch.cuda.device_count()}")
        except (RuntimeError, AssertionError):
            pass

    return device_obj


def get_device_info() -> dict:
    """
    Get detailed device information

    Returns:
        Dictionary with device details
    """
    info = {
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "current_device": str(torch.cuda.current_device()) if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

    return info
