"""Run MIRAGE on MIRA-Bench downloaded from the Hugging Face Hub.

All other arguments are forwarded to inference.py, e.g.
    python quick_start.py --model flux2_klein9b --output-dir results/flux2_klein9b
"""

import sys
from pathlib import Path
from huggingface_hub import snapshot_download
import inference
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", default="ziqiangoodgood/MIRA-Bench-v1.1")
    known, rest = parser.parse_known_args(sys.argv[1:])

    root = Path(snapshot_download(known.dataset, repo_type="dataset")) / "benchmark"
    paths = {
        "--image-root": root,
        "--instruction-jsonl": root / "annotations.jsonl",
        "--crop-instruction-jsonl": root / "crops" / "crop_instruction.jsonl",
    }
    argv = rest + [str(x) for pair in paths.items() for x in pair]
    inference.main(inference.build_parser().parse_args(argv))
