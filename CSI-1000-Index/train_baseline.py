#!/usr/bin/env python3
"""样本内训练参考 MLP / Transformer；最终只保存固定 checkpoint。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from runtime_limits import configure_environment, configure_torch

# 必须在 NumPy/PyTorch 初始化线程池之前设置。
_STARTUP_CPU_THREADS = configure_environment()

import numpy as np
import torch

from baseline_common import (
    cross_section_zscore,
    forward_returns,
    quick_boundaries,
    rolling_boundaries,
    train_mlp,
    train_transformer,
)
from sufe_backtest import alpha158_feature_names, load_features, load_panel
from sufe_backtest.data import panel_window


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="只跑最后一个短样本折")
    parser.add_argument("--model", choices=("mlp", "transformer"), default="mlp")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    config_path = Path(__file__).parent / "configs" / f"baseline_{args.model}.json"
    config = json.loads(config_path.read_text())
    data_root = args.data_root or config["data_root"]
    default_output = "work/baseline" if args.model == "mlp" else "work/transformer_baseline"
    output = Path(args.output or default_output)
    output.mkdir(parents=True, exist_ok=True)
    panel = load_panel(data_root)
    names = alpha158_feature_names(data_root)
    folds = [quick_boundaries(panel["dates"])] if args.quick else rolling_boundaries(panel["dates"])
    reports = []
    final = None
    for index, fold in enumerate(folds, 1):
        print(f"fold {index}/{len(folds)}: test {fold['test_start'].date()} ~ {fold['test_end'].date()}")
        data = load_features(data_root, panel, names, fold["start"], fold["end"])
        sliced, rows = panel_window(panel, fold["start"], fold["end"])
        forward = forward_returns(sliced, 5)
        coverage = np.isfinite(data["features"]).mean(axis=2)
        valid = np.isfinite(forward) & np.isfinite(sliced["data"][:, 1, :]) & (coverage >= 0.5)
        labels = cross_section_zscore(forward, valid)
        base = int(rows[0])
        if args.model == "mlp":
            model, mean, std, best_ic = train_mlp(
                data["features"], labels,
                fold["train"] - base, fold["valid"] - base,
                hidden=config["hidden"], epochs=args.epochs or (2 if args.quick else config["epochs"]),
                lr=config["lr"], seed=config["seed"], device=config.get("device", "cpu"))
        else:
            transformer_config = {key: config[key] for key in (
                "sequence_length", "d_model", "nhead", "num_layers",
                "dim_feedforward", "dropout")}
            model, mean, std, best_ic = train_transformer(
                data["features"], labels,
                fold["train"] - base, fold["valid"] - base,
                **transformer_config,
                epochs=args.epochs or (2 if args.quick else config["epochs"]),
                lr=config["lr"], seed=config["seed"], device=config.get("device", "cpu"))
        final = (model, mean, std, best_ic, fold)
        reports.append({"fold": index, "valid_ic": best_ic,
                        "test_start": str(fold["test_start"].date()),
                        "test_end": str(fold["test_end"].date())})
    model, mean, std, best_ic, fold = final
    checkpoint = {
        "model_state": {key: value.cpu() for key, value in model.state_dict().items()},
        "hidden": config["hidden"] if args.model == "mlp" else None,
        "feature_names": names,
        "feature_mean": mean,
        "feature_std": std,
        "min_coverage": 0.5,
        "test_start": str(fold["test_start"].date()),
        "test_end": str(fold["test_end"].date()),
    }
    if args.model == "transformer":
        checkpoint.pop("hidden")
        checkpoint.update({
            "model_type": "transformer",
            "transformer_config": transformer_config,
        })
    checkpoint_path = output / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    (output / "test_window.json").write_text(json.dumps({
        "start": checkpoint["test_start"], "end": checkpoint["test_end"],
    }), encoding="utf-8")
    report = {
        "mode": "quick" if args.quick else "full", "folds": reports,
        "final_valid_ic": best_ic, "feature_count": len(names),
        "loss": "mean_daily(1 - cross_sectional_pearson_ic)",
    }
    if args.model == "transformer":
        report.update({"model_type": "transformer", **transformer_config})
    (output / "train_report.json").write_text(json.dumps(
        report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {checkpoint_path}")


if __name__ == "__main__":
    configure_torch(_STARTUP_CPU_THREADS)
    main()
