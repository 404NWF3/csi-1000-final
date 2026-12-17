"""Package a fixed Alpha158 MLP or Transformer checkpoint as a submission ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import zipfile

import torch

FEATURE_COUNT = 138
STARTUP = Path(__file__).resolve().parent
ADAPTER_PATH = STARTUP / "adapters" / "alpha158_mlp.py"
TRANSFORMER_ADAPTER_PATH = STARTUP / "adapters" / "alpha158_transformer.py"
ADAPTERS = {
    "mlp": ADAPTER_PATH,
    "transformer": TRANSFORMER_ADAPTER_PATH,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint(checkpoint_path: Path) -> dict:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")
    return checkpoint


def _checkpoint_model(checkpoint: dict) -> str:
    # Historical MLP checkpoints have no model_type; that absence remains valid.
    model_type = checkpoint.get("model_type", "mlp")
    if model_type not in ADAPTERS:
        raise ValueError(f"unsupported checkpoint model_type: {model_type}")
    return model_type


def _validate_feature_names(checkpoint: dict) -> list[str]:
    names = list(checkpoint["feature_names"])
    if len(names) != FEATURE_COUNT:
        raise ValueError(
            f"checkpoint must contain {FEATURE_COUNT} feature names, got {len(names)}"
        )
    if not all(isinstance(name, str) for name in names):
        raise ValueError("every feature name must be a string")
    return names


def _feature_names(checkpoint_path: Path) -> list[str]:
    """Backward-compatible helper for callers that only need feature metadata."""
    return _validate_feature_names(_load_checkpoint(checkpoint_path))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--model", choices=("auto", "mlp", "transformer"), default="auto",
        help="默认从 checkpoint 的 model_type 识别；旧 MLP checkpoint 视为 mlp",
    )
    args = parser.parse_args(argv)

    default_checkpoint = (
        "work/transformer_baseline/checkpoint.pt"
        if args.model == "transformer" else "work/baseline/checkpoint.pt"
    )
    checkpoint_path = Path(args.checkpoint or default_checkpoint).expanduser()
    checkpoint = _load_checkpoint(checkpoint_path)
    detected_model = _checkpoint_model(checkpoint)
    if args.model != "auto" and args.model != detected_model:
        raise ValueError(
            f"--model {args.model} does not match checkpoint model_type {detected_model}"
        )
    model_type = detected_model
    output_path = Path(
        args.output or f"submission/alpha158_{model_type}_baseline.zip"
    ).expanduser()
    if checkpoint_path.resolve() == output_path.resolve():
        raise ValueError("--output must not overwrite --checkpoint")

    feature_names = _validate_feature_names(checkpoint)
    adapter_bytes = ADAPTERS[model_type].read_bytes()
    adapter_sha256 = hashlib.sha256(adapter_bytes).hexdigest()
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    feature_set_sha256 = hashlib.sha256(
        "\n".join(feature_names).encode("utf-8")
    ).hexdigest()

    from sufe_backtest import __version__ as backtest_version

    manifest = {
        "format_version": 1,
        "engine": "stock_alpha158_checkpoint_v1",
        "feature_set": "alpha158",
        "feature_count": FEATURE_COUNT,
        "feature_names": feature_names,
        "feature_set_sha256": feature_set_sha256,
        "checkpoint_file": "checkpoint.pt",
        "checkpoint_sha256": checkpoint_sha256,
        "adapter_file": "adapter.py",
        "adapter_sha256": adapter_sha256,
        "backtest_version": str(backtest_version),
        "created_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    if model_type == "transformer":
        transformer_config = dict(checkpoint["transformer_config"])
        manifest.update({
            "model_type": "transformer",
            "sequence_length": int(transformer_config["sequence_length"]),
            "transformer_config": transformer_config,
        })
    # Keep the historical MLP manifest schema byte-for-byte compatible in fields.
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    sums = "".join(
        f"{digest}  {filename}\n"
        for digest, filename in (
            (adapter_sha256, "adapter.py"),
            (checkpoint_sha256, "checkpoint.pt"),
            (manifest_sha256, "manifest.json"),
        )
    ).encode("ascii")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        output_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("manifest.json", manifest_bytes)
        archive.writestr("adapter.py", adapter_bytes)
        archive.write(checkpoint_path, arcname="checkpoint.pt")
        archive.writestr("SHA256SUMS", sums)

    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
