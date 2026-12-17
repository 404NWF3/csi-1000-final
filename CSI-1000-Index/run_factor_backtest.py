#!/usr/bin/env python3
"""在样本内数据上计算自己的因子集、检查未来函数并回测；不生成因子缓存。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from runtime_limits import configure_environment, configure_torch

_STARTUP_CPU_THREADS = configure_environment()

import pandas as pd

from sufe_backtest import (
    BacktestConfig, Backtester, FactorData, attach_in_universe, check_factor_causality,
    compute_factor_table, available_columns, load_panel,
)

from factor_example import Momentum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None, help="截止日，左闭右开")
    parser.add_argument("--lookback", type=int, default=None, help="默认取因子集的 lookback")
    parser.add_argument("--output", default="work/factor_example_backtest.json")
    args = parser.parse_args()
    startup = Path(__file__).parent
    default = json.loads((startup / "configs" / "baseline_mlp.json").read_text())
    root = Path(args.data_root or default["data_root"])
    panel = load_panel(root)
    start = args.start or str(panel["dates"][-120].date())
    end = args.end or str((panel["dates"][-1] + pd.Timedelta(days=1)).date())
    lookback = args.lookback or Momentum.lookback

    # 想知道有哪些列可用：print(available_columns(root, "alpha101"))
    data, panel = FactorData.for_evaluation(root, oos_start=start, oos_end=end, lookback=lookback)
    frame = compute_factor_table(data, [Momentum])
    check_factor_causality(data, Momentum, frame)       # 截断输入重算，历史值必须不变
    table = attach_in_universe(frame, dates=data.dates, instruments=data.instruments,
                               weight_path=root / "index_weight.parquet")
    print("因子:", [c for c in table.columns if c not in ("time", "secCode", "in_universe")],
          "行数:", len(table), "读取:", data.loaded)

    result = Backtester(BacktestConfig(data_root=root)).run(
        table[["time", "secCode", "Momentum.mom5"]], panel, start=start, end=end)
    payload = {"start": result["start"], "end": result["end"],
               "metrics": result["metrics"], "protocol": result["protocol"]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    configure_torch(_STARTUP_CPU_THREADS)
    main()
