#!/usr/bin/env python3
"""一条命令完成环境检查、训练、样本内回测和提交包生成。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--model", choices=("mlp", "transformer", "all"), default="mlp")
    args = parser.parse_args()
    startup = Path(__file__).parent.resolve()

    def run(script, *extra, work=None):
        command = [sys.executable, str(startup / script)]
        if args.data_root and script != "package_submission.py":
            command += ["--data-root", args.data_root]
        command += ["--work-dir", str(work)] if script == "run_backtest.py" else []
        command += list(extra)
        print("+", " ".join(command), flush=True)
        subprocess.run(command, cwd=startup, check=True)

    run("00_check_env.py")
    models = ("mlp", "transformer") if args.model == "all" else (args.model,)
    archives = []
    for model_type in models:
        work = startup / "work" / (
            "baseline" if model_type == "mlp" else "transformer_baseline")
        work.mkdir(parents=True, exist_ok=True)
        archive = startup / "submission" / f"alpha158_{model_type}_baseline.zip"
        run("train_baseline.py", "--model", model_type, "--output", str(work),
            *(["--quick"] if args.quick else []))
        run("run_backtest.py", "--model", model_type, work=work)
        run("package_submission.py", "--model", model_type,
            "--checkpoint", str(work / "checkpoint.pt"), "--output", str(archive))
        archives.append(archive)
        print(f"完成：可上传 submission/{archive.name}")
    if args.model == "all":
        print("已按 MLP → Transformer 顺序生成两个提交 ZIP。")


if __name__ == "__main__":
    main()
