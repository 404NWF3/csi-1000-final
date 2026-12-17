#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

from runtime_limits import (
    configure_environment,
    configure_torch,
    cpu_affinity_count,
    cpu_quota_count,
)

_STARTUP_CPU_THREADS = configure_environment()

import pyarrow as pa
import torch
import sufe_backtest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    startup = Path(__file__).parent
    config = json.loads((startup / "configs" / "baseline_mlp.json").read_text())
    data_root = args.data_root or os.environ.get("SUFE_BT_DATA_ROOT") or config["data_root"]
    panel = sufe_backtest.load_panel(data_root)
    names = sufe_backtest.alpha158_feature_names(data_root)
    assert len(names) == 138
    print({
        "sufe_backtest": sufe_backtest.__version__,
        "torch": torch.__version__,
        "panel_days": len(panel["dates"]),
        "stocks": len(panel["coins"]),
        "features": len(names),
        "cpu_affinity": cpu_affinity_count(),
        "cpu_quota": cpu_quota_count(),
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "pyarrow_cpu_threads": pa.cpu_count(),
        "data_root": data_root,
    })


if __name__ == "__main__":
    configure_torch(_STARTUP_CPU_THREADS)
    main()
