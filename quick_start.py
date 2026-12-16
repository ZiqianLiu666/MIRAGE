"""Run MIRAGE on MIRA-Bench downloaded from the Hugging Face Hub.

All other arguments are forwarded to inference.py, e.g.
    python quick_start.py --model flux2_klein9b --output-dir results/flux2_klein9b
"""

from pathlib import Path

from huggingface_hub import snapshot_download

import inference

if __name__ == "__main__":
    parser = inference.build_parser()
    for action in parser._actions:
        if action.dest in {"image_root", "instruction_jsonl", "crop_instruction_jsonl"}:
            action.required = False
    parser.add_argument("--dataset", default="ziqiangoodgood/MIRA-Bench-v1.1")
    parser.add_argument("--oracle", action="store_true", help="use human-annotated boxes (crops_human/)")
    args = parser.parse_args()

    root = Path(snapshot_download(args.dataset, repo_type="dataset")) / "benchmark"
    if args.dataset == "ziqiangoodgood/MIRA-Bench-v1.0":
        if args.oracle:
            parser.error("--oracle is only supported for MIRA-Bench v1.1.")
        crop_dir = "crops"
    else:
        crop_dir = "crops_human" if args.oracle else "crops_gemma4_vlm"
    
    crop_jsonl = root / crop_dir / "crop_instruction.jsonl"
    
    if not crop_jsonl.is_file():
        raise FileNotFoundError(f"Missing crop annotations: {crop_jsonl}")
    
    print(f"Using crop annotations: {crop_dir}")

    args.image_root = str(root)
    args.instruction_jsonl = str(root / "annotations.jsonl")
    args.crop_instruction_jsonl = str(crop_jsonl)
    inference.main(args)
