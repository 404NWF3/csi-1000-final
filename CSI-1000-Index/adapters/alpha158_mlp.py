"""Fixed-checkpoint MLP adapter for the 138-column Alpha158 feature set."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURE_COUNT = 138


def _inference_device() -> torch.device:
    requested = os.environ.get("SUFE_DEVICE", "auto").strip() or "auto"
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        requested = "cpu"  # 无驱动或无可用卡时仍然可以完成评价
    return torch.device(requested)


def _feature_vector(checkpoint: dict, key: str) -> np.ndarray:
    values = np.asarray(checkpoint[key], dtype=np.float32)
    if values.shape != (FEATURE_COUNT,):
        raise ValueError(f"{key} must have shape ({FEATURE_COUNT},), got {values.shape}")
    return values


def load_model(ckpt_path: str):
    """加载一次固定 checkpoint；优先使用平台分配的 GPU。"""
    device = _inference_device()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")

    feature_names = list(checkpoint["feature_names"])
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError(
            f"checkpoint must contain {FEATURE_COUNT} feature names, "
            f"got {len(feature_names)}"
        )

    layers = []
    input_size = FEATURE_COUNT
    for width in checkpoint["hidden"]:
        output_size = int(width)
        layers.extend((nn.Linear(input_size, output_size), nn.ReLU()))
        input_size = output_size
    layers.append(nn.Linear(input_size, 1))
    network = nn.Sequential(*layers)
    network.load_state_dict(checkpoint["model_state"])
    network.eval().to(device)

    min_coverage = float(checkpoint["min_coverage"])
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be between 0 and 1")

    return {
        "network": network,
        "device": device,
        "feature_names": feature_names,
        "feature_mean": torch.as_tensor(
            _feature_vector(checkpoint, "feature_mean"), device=device),
        "feature_std": torch.as_tensor(
            _feature_vector(checkpoint, "feature_std"), device=device),
        "min_coverage": min_coverage,
    }


def predict(model, data):
    """Predict one score per date/instrument without fitting or panel scaling."""
    features = np.asarray(data["features"], dtype=np.float32)
    if features.ndim != 3 or features.shape[2] != FEATURE_COUNT:
        raise ValueError(
            f"features must have shape (T, C, {FEATURE_COUNT}), got {features.shape}"
        )
    if list(data["feature_names"]) != model["feature_names"]:
        raise ValueError("input feature_names do not match checkpoint order")

    dates = data["dates"]
    instruments = data["instruments"]
    if features.shape[:2] != (len(dates), len(instruments)):
        raise ValueError("features, dates, and instruments have inconsistent shapes")

    # 按日期分批：GPU 同时完成覆盖率、标准化和推理，避免在 CPU 上
    # 再创建一份完整的 T×C×F 标准化面板。批次之间没有任何状态。
    try:
        batch_days = max(1, min(256, int(os.environ.get("SUFE_PREDICT_DAYS_PER_BATCH", "32"))))
    except ValueError:
        batch_days = 32
    device = model["device"]
    scores = np.full(features.shape[:2], np.nan, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(dates), batch_days):
            end = min(start + batch_days, len(dates))
            batch = torch.as_tensor(features[start:end], dtype=torch.float32, device=device)
            coverage = torch.isfinite(batch).to(torch.float32).mean(dim=2)
            normalized = (batch - model["feature_mean"]) / model["feature_std"]
            torch.nan_to_num(normalized, out=normalized, nan=0.0, posinf=0.0, neginf=0.0)
            output = model["network"](normalized).squeeze(-1)
            output[coverage < model["min_coverage"]] = float("nan")
            scores[start:end] = output.cpu().numpy()
    return pd.DataFrame(scores, index=dates, columns=instruments)
