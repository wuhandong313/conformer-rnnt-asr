"""Launch the D208 Phone69 control from this checkout on an Apple GPU."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import mkdtemp

import yaml


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/phone69_460h_tadastride_s4_s42.yaml"
STATS = (ROOT / "papers/phone69_460h_cpu_authoritative_20261108/supporting"
         / "original_archive/inputs/global_stats.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path.home() / "Datasets/phone69-460h",
                        help="Prepared directory containing LibriSpeech/")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "output/local_mps/tadastride_d208/runs")
    parser.add_argument("--max-steps", type=int, help="Stop after this many optimizer steps for a local check")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    import torch

    if not torch.backends.mps.is_available():
        parser.error("This interpreter requires PyTorch with MPS available")
    cfg = yaml.safe_load(RECIPE.read_text())
    if (cfg["model"]["paper_control"]["method"] != "tadastride"
            or cfg["model"]["compression"].get("execution_backend") != "tadastride_dense"):
        parser.error("This launcher requires the guarded TadaStride recipe")
    data_root = args.data_root.expanduser().resolve()
    for subset in [*cfg["data"]["train_subset"], cfg["data"]["val_subset"]]:
        if not (data_root / "LibriSpeech" / subset).is_dir():
            parser.error(f"Missing prepared subset: {data_root / 'LibriSpeech' / subset}")

    cfg["model"]["time_reduction_input_dim"] = 208
    cfg["trainer"].update(accelerator="mps", devices=1)
    cfg["data"].update(num_workers=0, max_token_limit=768)
    if args.max_steps:
        cfg["training"]["max_steps"] = args.max_steps
        cfg["trainer"]["val_check_interval"] = min(cfg["trainer"]["val_check_interval"], args.max_steps)
    runs = args.runs_dir.expanduser().resolve()
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="check-" if args.max_steps else "full-", dir=runs))
    cfg["paths"].update(dataset_path=str(data_root), global_stats_path=str(STATS), exp_dir=str(run))
    cfg["tokenizer"]["vocab_path"] = str(ROOT / cfg["tokenizer"]["vocab_path"])
    config_path = run / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"TadaStride D208 | MPS | config: {config_path}", flush=True)
    os.execv(sys.executable, [sys.executable, "-u", str(ROOT / "train.py"), str(config_path)])


if __name__ == "__main__":
    main()
