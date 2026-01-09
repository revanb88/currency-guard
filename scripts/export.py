from __future__ import annotations

import argparse
from pathlib import Path

from currency_guard.config import load_config, parse_paths
from currency_guard.logging_utils import setup_logging
from currency_guard.ml.export_onnx import export_sklearn_pipelines_to_onnx
from currency_guard.utils.paths import repo_root_from_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/export.yaml)")
    args = parser.parse_args()

    repo_root = repo_root_from_file(__file__)
    cfg = load_config(repo_root / Path(args.config))
    setup_logging(cfg)
    paths = parse_paths(cfg, repo_root=repo_root)

    exp = cfg["export"]
    in_joblib = exp["input_joblib"]
    out_onnx = exp["output_onnx"]

    export_sklearn_pipelines_to_onnx(
        denom_joblib=(repo_root / in_joblib["denom_pipeline"]).resolve(),
        counterfeit_joblib=(repo_root / in_joblib["counterfeit_pipeline"]).resolve(),
        denom_out=(repo_root / out_onnx["denom_pipeline"]).resolve(),
        counterfeit_out=(repo_root / out_onnx["counterfeit_pipeline"]).resolve(),
    )


if __name__ == "__main__":
    main()

