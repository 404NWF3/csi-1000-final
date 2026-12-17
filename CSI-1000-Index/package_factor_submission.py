#!/usr/bin/env python3
"""把因子集协议的单文件 Model 与固定 checkpoint 打成可上传 ZIP。"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import zipfile

ENGINE = "stock_factor_sets_v1"
MAX_CODE_BYTES = 2 << 20
MAX_CHECKPOINT_BYTES = 512 << 20


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_limited(path: Path, limit: int, label: str) -> bytes:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} 必须是普通文件且不能是符号链接：{path}")
    size = path.stat().st_size
    if not 0 < size <= limit:
        raise ValueError(f"{label} 必须非空且不超过 {limit >> 20} MB")
    with path.open("rb") as source:
        content = source.read(limit + 1)
        if len(content) > limit or source.read(1):
            raise ValueError(f"{label} 超过大小上限")
    return content


def build_archive(code_path: Path, checkpoint_path: Path, output_path: Path) -> Path:
    code_path = code_path.expanduser().resolve()
    checkpoint_path = checkpoint_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if output_path in {code_path, checkpoint_path}:
        raise ValueError("--output 不能覆盖代码或 checkpoint")
    code = _read_limited(code_path, MAX_CODE_BYTES, "代码")
    checkpoint = _read_limited(checkpoint_path, MAX_CHECKPOINT_BYTES, "checkpoint")
    try:
        code.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("代码必须是 UTF-8 Python 文本") from exc

    from sufe_backtest import __version__ as backtest_version
    manifest = {
        "format_version": 1,
        "engine": ENGINE,
        "adapter_file": "adapter.py",
        "adapter_sha256": _digest(code),
        "checkpoint_file": "checkpoint.pt",
        "checkpoint_sha256": _digest(checkpoint),
        "backtest_version": str(backtest_version),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    contents = {
        "manifest.json": manifest_bytes,
        "adapter.py": code,
        "checkpoint.pt": checkpoint,
    }
    sums = "".join(f"{_digest(content)}  {name}\n" for name, content in contents.items()).encode("ascii")
    contents["SHA256SUMS"] = sums

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, help="包含一个 Model 及其 FactorSet 的单个 .py")
    parser.add_argument("--checkpoint", required=True, help="固定 checkpoint；扩展名不限")
    parser.add_argument("--output", default="submission/factor_model.zip")
    args = parser.parse_args()
    output = build_archive(Path(args.code), Path(args.checkpoint), Path(args.output))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
