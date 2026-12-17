"""startup 参考模型：样本内标签、截面 IC Loss 与固定 checkpoint。"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn


def forward_returns(panel: dict, holding: int = 5) -> np.ndarray:
    px = np.asarray(panel["data"][:, 5, :], dtype=np.float64)
    out = np.full_like(px, np.nan)
    if len(px) > holding + 1:
        out[:len(px) - holding - 1] = px[1 + holding:] / px[1:len(px) - holding] - 1.0
    return out


def cross_section_zscore(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(x)
    count = valid.sum(axis=1, keepdims=True)
    sums = np.where(valid, x, 0).sum(axis=1, keepdims=True)
    mean = sums / np.maximum(count, 1)
    centered = np.where(valid, x - mean, 0)
    var = (centered ** 2).sum(axis=1, keepdims=True) / np.maximum(count, 1)
    std = np.sqrt(var)
    out = np.full_like(x, np.nan)
    np.divide(centered, std, out=out, where=(std > 0) & valid)
    return out


def _masked_ic(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(target)
    if valid.sum() < 10:
        return np.nan
    x, y = pred[valid], target[valid]
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else np.nan


def evaluate_days(model, features, labels, days, mean, std, device):
    scores = []
    model.eval()
    with torch.no_grad():
        for day in days:
            valid = np.isfinite(labels[day])
            if valid.sum() < 10:
                continue
            x = np.nan_to_num((features[day] - mean) / std, nan=0.0)
            pred = model(torch.as_tensor(x, dtype=torch.float32, device=device)).squeeze(-1).cpu().numpy()
            ic = _masked_ic(pred, labels[day])
            if np.isfinite(ic):
                scores.append(ic)
    return float(np.mean(scores)) if scores else float("nan")


def train_mlp(features, labels, train_days, valid_days, *, hidden=(64, 32), epochs=5,
              lr=1e-3, seed=42, device="cpu", log=print):
    """每个 batch 是一个完整交易日截面，不能随机混合日期计算 IC Loss。"""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    log(f"training device: {device}")
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    train_days = np.asarray(train_days, dtype=int)
    valid_days = np.asarray(valid_days, dtype=int)
    mean = np.nanmean(features[train_days], axis=(0, 1))
    std = np.nanstd(features[train_days], axis=(0, 1))
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)

    layers = []
    previous = features.shape[2]
    for width in hidden:
        layers.extend([nn.Linear(previous, int(width)), nn.ReLU()])
        previous = int(width)
    layers.append(nn.Linear(previous, 1))
    model = nn.Sequential(*layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr))
    best_ic = -np.inf
    best_state = None
    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses = []
        shuffled = np.random.permutation(train_days)
        for day in shuffled:
            valid = np.isfinite(labels[day])
            if valid.sum() < 10:
                continue
            x = np.nan_to_num((features[day] - mean) / std, nan=0.0)
            y = labels[day]
            x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
            y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
            mask_t = torch.as_tensor(valid, dtype=torch.bool, device=device)
            pred = model(x_t).squeeze(-1)[mask_t]
            target = y_t[mask_t]
            px = pred - pred.mean()
            py = target - target.mean()
            denom = torch.sqrt((px * px).sum() * (py * py).sum()) + 1e-12
            loss = 1.0 - (px * py).sum() / denom
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_ic = evaluate_days(model, features, labels, valid_days, mean, std, device)
        log(f"epoch {epoch}: loss={np.mean(losses) if losses else float('nan'):.5f} val_ic={val_ic:.4f}")
        if np.isfinite(val_ic) and val_ic > best_ic:
            best_ic = val_ic
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("验证集没有有效截面 IC，无法选择 checkpoint")
    model.load_state_dict(best_state)
    return model, mean, std, best_ic


def _transformer_day_input(features, day, sequence_length, mean, std, device):
    """Materialize one C×L×F window, never the complete T×C×L×F tensor."""
    window = features[day - sequence_length + 1:day + 1]
    window = np.transpose(window, (1, 0, 2))
    normalized = np.nan_to_num(
        (window - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.as_tensor(normalized, dtype=torch.float32, device=device)


def evaluate_transformer_days(model, features, labels, days, mean, std, device,
                              sequence_length):
    scores = []
    model.eval()
    with torch.no_grad():
        for day in days:
            if day < sequence_length - 1:
                continue
            valid = np.isfinite(labels[day])
            if valid.sum() < 10:
                continue
            x_t = _transformer_day_input(
                features, int(day), sequence_length, mean, std, device)
            pred = model(x_t).squeeze(-1).cpu().numpy()
            ic = _masked_ic(pred, labels[day])
            if np.isfinite(ic):
                scores.append(ic)
    return float(np.mean(scores)) if scores else float("nan")


def train_transformer(features, labels, train_days, valid_days, *,
                      sequence_length=20, d_model=64, nhead=4, num_layers=2,
                      dim_feedforward=128, dropout=0.1, epochs=5, lr=1e-4,
                      seed=42, device="cpu", log=print):
    """Train a causal encoder with the same daily IC objective as the MLP.

    Each optimizer step sees one complete prediction-day cross-section. Its
    finite past window is gathered on demand, so memory does not scale with
    T×C×L×F. Labels and normalization remain identical to ``train_mlp``.
    """
    from adapters.alpha158_transformer import Alpha158Transformer, resolve_training_device

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = resolve_training_device(device)
    log(f"training device: {device}")
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    train_days = np.asarray(train_days, dtype=int)
    valid_days = np.asarray(valid_days, dtype=int)
    sequence_length = int(sequence_length)
    mean = np.nanmean(features[train_days], axis=(0, 1))
    std = np.nanstd(features[train_days], axis=(0, 1))
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)

    model = Alpha158Transformer(
        feature_count=features.shape[2], sequence_length=sequence_length,
        d_model=d_model, nhead=nhead, num_layers=num_layers,
        dim_feedforward=dim_feedforward, dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr))
    best_ic = -np.inf
    best_state = None
    for epoch in range(1, int(epochs) + 1):
        model.train()
        losses = []
        shuffled = np.random.permutation(train_days)
        for day in shuffled:
            if day < sequence_length - 1:
                continue
            valid = np.isfinite(labels[day])
            if valid.sum() < 10:
                continue
            x_t = _transformer_day_input(
                features, int(day), sequence_length, mean, std, device)
            y_t = torch.as_tensor(labels[day], dtype=torch.float32, device=device)
            mask_t = torch.as_tensor(valid, dtype=torch.bool, device=device)
            pred = model(x_t).squeeze(-1)[mask_t]
            target = y_t[mask_t]
            px = pred - pred.mean()
            py = target - target.mean()
            denom = torch.sqrt((px * px).sum() * (py * py).sum()) + 1e-12
            loss = 1.0 - (px * py).sum() / denom
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_ic = evaluate_transformer_days(
            model, features, labels, valid_days, mean, std, device, sequence_length)
        log(f"epoch {epoch}: loss={np.mean(losses) if losses else float('nan'):.5f} val_ic={val_ic:.4f}")
        if np.isfinite(val_ic) and val_ic > best_ic:
            best_ic = val_ic
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("验证集没有有效截面 IC，无法选择 checkpoint")
    model.load_state_dict(best_state)
    return model, mean, std, best_ic


def rolling_boundaries(dates):
    """2021—2024年：三年训练 → 季度验证 → 半年测试，半年滚动。"""
    dates = pd.DatetimeIndex(dates)
    folds = []
    first = pd.Timestamp("2021-01-01")
    last = min(pd.Timestamp("2024-11-01"), dates[-1])
    for retrain in pd.date_range(first, last, freq="6MS"):
        test_start = int(dates.searchsorted(retrain))
        test_end = int(dates.searchsorted(retrain + pd.DateOffset(months=6)))
        valid_start = int(dates.searchsorted(retrain - pd.DateOffset(months=3)))
        train_start = int(dates.searchsorted(retrain - pd.DateOffset(months=3, years=3)))
        train_end = valid_start - 6
        valid_end = test_start - 6
        if train_end - train_start < 250 or valid_end - valid_start < 30 \
                or test_end - test_start < 30:
            continue
        folds.append({
            "train": np.arange(train_start, train_end),
            "valid": np.arange(valid_start, valid_end),
            "test": np.arange(test_start, test_end),
            "start": dates[train_start],
            "end": dates[test_end - 1] + pd.Timedelta(days=1),
            "test_start": retrain,
            "test_end": dates[test_end - 1] + pd.Timedelta(days=1),
        })
    if not folds:
        raise ValueError("样本内数据不足以生成2021—2024年三年/季度/半年滚动折")
    return folds


def quick_boundaries(dates):
    """最后一个短样本折：70日训练、30日验证、至少30日测试，段间留6日。"""
    dates = pd.DatetimeIndex(dates)
    if len(dates) < 150:
        raise ValueError("quick 模式至少需要150个样本内交易日")
    offset = len(dates) - 150
    dates = dates[-150:]
    return {
        "train": np.arange(offset, offset + 70),
        "valid": np.arange(offset + 76, offset + 106),
        "test": np.arange(offset + 112, len(dates) + offset),
        "start": dates[0],
        "end": dates[-1] + pd.Timedelta(days=1),
        "test_start": dates[112],
        "test_end": dates[-1] + pd.Timedelta(days=1),
    }
