"""Run MIRAGE on MIRA-Bench downloaded from the Hugging Face Hub.

All other arguments are forwarded to inference.py, e.g.
    python quick_start.py --model flux2_klein9b --output-dir results/flux2_klein9b
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

import inference

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", default="ziqiangoodgood/MIRA-Bench-v1.1")
    parser.add_argument("--oracle", action="store_true")
    known, rest = parser.parse_known_args(sys.argv[1:])

    root = Path(snapshot_download(known.dataset, repo_type="dataset")) / "benchmark"
    if known.oracle:
        crop_jsonl = root / "crops_human" / "crop_instruction.jsonl"
    else:
        crop_jsonl = root / "crops_gemma4_vlm" / "crop_instruction.jsonl"
        if not crop_jsonl.is_file():
            crop_jsonl = root / "crops" / "crop_instruction.jsonl"

    paths = {
        "--image-root": root,
        "--instruction-jsonl": root / "annotations.jsonl",
        "--crop-instruction-jsonl": crop_jsonl,
    }
    argv = rest + [str(x) for pair in paths.items() for x in pair]
    inference.main(inference.build_parser().parse_args(argv))
