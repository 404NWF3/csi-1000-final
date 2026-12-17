#!/usr/bin/env python3
"""加载固定 checkpoint，在样本内测试窗执行一次 VWAP 回测。"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from runtime_limits import configure_environment, configure_torch

_STARTUP_CPU_THREADS = configure_environment()

import torch

from sufe_backtest import BacktestConfig, Backtester, alpha158_feature_names, load_features, load_panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--work-dir", default="work/baseline")
    parser.add_argument("--model", choices=("auto", "mlp", "transformer"), default="auto")
    args = parser.parse_args()
    work = Path(args.work_dir)
    startup = Path(__file__).parent
    model_type = args.model
    if model_type == "auto":
        checkpoint = torch.load(work / "checkpoint.pt", map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint must be a dictionary")
        model_type = checkpoint.get("model_type", "mlp")
        if model_type not in ("mlp", "transformer"):
            raise ValueError(f"unsupported checkpoint model_type: {model_type}")
        del checkpoint
    config_json = json.loads(
        (startup / "configs" / f"baseline_{model_type}.json").read_text())
    data_root = args.data_root or config_json["data_root"]
    window = json.loads((work / "test_window.json").read_text())

    adapter_name = f"alpha158_{model_type}"
    spec = importlib.util.spec_from_file_location(
        adapter_name, startup / "adapters" / f"{adapter_name}.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    model = adapter.load_model(str(work / "checkpoint.pt"))
    panel = load_panel(data_root)
    names = alpha158_feature_names(data_root)
    load_start = window["start"]
    lookback = int(model.get("sequence_length", 1))
    if lookback > 1:
        test_start = int(panel["dates"].searchsorted(window["start"]))
        history_start = max(0, test_start - lookback + 1)
        load_start = panel["dates"][history_start]
    data = load_features(data_root, panel, names, load_start, window["end"])
    signal = adapter.predict(model, data)
    result = Backtester(BacktestConfig(data_root=data_root)).run(
        signal, panel, start=window["start"], end=window["end"])
    payload = {"start": result["start"], "end": result["end"],
               "metrics": result["metrics"], "protocol": result["protocol"]}
    (work / "backtest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    configure_torch(_STARTUP_CPU_THREADS)
    main()
