"""Fixed-checkpoint causal Transformer adapter for Alpha158 features."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURE_COUNT = 138


class Alpha158Transformer(nn.Module):
    """Project per-day features, encode causally, and predict from the last token."""

    def __init__(self, *, feature_count=FEATURE_COUNT, sequence_length=20,
                 d_model=64, nhead=4, num_layers=2, dim_feedforward=128,
                 dropout=0.1):
        super().__init__()
        feature_count = int(feature_count)
        sequence_length = int(sequence_length)
        d_model = int(d_model)
        nhead = int(nhead)
        num_layers = int(num_layers)
        dim_feedforward = int(dim_feedforward)
        dropout = float(dropout)
        if feature_count <= 0 or sequence_length <= 0 or d_model <= 0 \
                or nhead <= 0 or num_layers <= 0 or dim_feedforward <= 0:
            raise ValueError("Transformer dimensions and sequence_length must be positive")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.feature_count = feature_count
        self.sequence_length = sequence_length
        self.input_projection = nn.Linear(feature_count, d_model)
        self.position = nn.Parameter(torch.empty(1, sequence_length, d_model))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="relu", batch_first=True, norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, 1)
        # True entries are masked by MultiheadAttention. This buffer moves with
        # the model but need not be duplicated in every checkpoint state_dict.
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[1:] != (
                self.sequence_length, self.feature_count):
            raise ValueError(
                "features must have shape (N, "
                f"{self.sequence_length}, {self.feature_count}), got {tuple(features.shape)}"
            )
        hidden = self.input_projection(features) + self.position
        return self.encoder(hidden, mask=self.causal_mask)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Only the token for the requested prediction day produces a score.
        return self.output(self.encode(features)[:, -1, :])


def _inference_device() -> torch.device:
    requested = os.environ.get("SUFE_DEVICE", "auto").strip() or "auto"
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        requested = "cpu"
    return torch.device(requested)


def resolve_training_device(requested) -> torch.device:
    """Resolve config-selected training hardware with the same safe CPU fallback."""
    requested = str(requested).strip() or "cpu"
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        requested = "cpu"
    return torch.device(requested)


def _feature_vector(checkpoint: dict, key: str) -> np.ndarray:
    values = np.asarray(checkpoint[key], dtype=np.float32)
    if values.shape != (FEATURE_COUNT,):
        raise ValueError(f"{key} must have shape ({FEATURE_COUNT},), got {values.shape}")
    return values


def load_model(ckpt_path: str):
    """Load the self-describing fixed checkpoint exactly once."""
    device = _inference_device()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")
    if checkpoint.get("model_type") != "transformer":
        raise ValueError("checkpoint model_type must be 'transformer'")
    feature_names = list(checkpoint["feature_names"])
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError(
            f"checkpoint must contain {FEATURE_COUNT} feature names, got {len(feature_names)}"
        )
    config = dict(checkpoint["transformer_config"])
    network = Alpha158Transformer(feature_count=FEATURE_COUNT, **config)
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
        "sequence_length": int(config["sequence_length"]),
    }


def predict(model, data):
    """Predict the whole grid using only past windows; never fit or rescale panels."""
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

    lookback = model["sequence_length"]
    device = model["device"]
    scores = np.full(features.shape[:2], np.nan, dtype=np.float32)
    with torch.inference_mode():
        for day in range(lookback - 1, len(dates)):
            # A view of L complete daily cross-sections, transposed to C,L,F.
            # Only this C×L×F window is materialized on the inference device.
            window = np.transpose(features[day - lookback + 1:day + 1], (1, 0, 2))
            current_valid = torch.isfinite(
                torch.as_tensor(window[:, -1, :], dtype=torch.float32, device=device)
            ).to(torch.float32).mean(dim=1) >= model["min_coverage"]
            window_t = torch.as_tensor(window, dtype=torch.float32, device=device)
            normalized = (window_t - model["feature_mean"]) / model["feature_std"]
            torch.nan_to_num(normalized, out=normalized, nan=0.0, posinf=0.0, neginf=0.0)
            output = model["network"](normalized).squeeze(-1)
            output[~current_valid] = float("nan")
            scores[day] = output.cpu().numpy()
    return pd.DataFrame(scores, index=dates, columns=instruments)
