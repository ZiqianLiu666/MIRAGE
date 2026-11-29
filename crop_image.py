import argparse
import json
import os
import time

import torch
from PIL import Image
from tqdm import tqdm

from mirage.vlm import BACKENDS, load_vlm, parse_instructions, to_pixels


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split each editing instruction into local edits and localize their targets with a VLM."
    )
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--instruction-jsonl", required=True)
    parser.add_argument("--output-dir", required=True, help="where the crops are saved")
    parser.add_argument("--out-jsonl", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="skip images whose crop files are already saved")
    mode.add_argument("--overwrite", dest="resume", action="store_false", help="recompute all images (default)")
    parser.set_defaults(resume=False)
    parser.add_argument("--vlm", default="qwen35", choices=BACKENDS)
    parser.add_argument("--vlm-model-id", help="override the default checkpoint of --vlm")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42, help="random seed for model sampling")
    parser.add_argument("--padding", type=int, default=10, help="pixels added around each box")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return parser.parse_args()


def load_completed(out_jsonl, output_dir, expected_counts):
    if not os.path.isfile(out_jsonl):
        return {}
    grouped = {}
    with open(out_jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                grouped.setdefault(record["original_image"], []).append(record)

    completed = {}
    for name, records in grouped.items():
        if name not in expected_counts:
            continue
        expected = expected_counts[name]
        if expected is not None and len(records) != expected:
            continue
        if any(r.get("num_crops", len(records)) != len(records) for r in records):
            continue
        if all(os.path.isfile(os.path.join(output_dir, name, r["image"])) for r in records):
            completed[name] = records
    return completed


def main():
    args = parse_args()
    with open(args.instruction_jsonl, encoding="utf-8") as f:
        annotations = {r["image"]: r for r in (json.loads(line) for line in f if line.strip())}
    instructions = {name: record["editing_instruction"] for name, record in annotations.items()}
    expected_counts = {
        name: len(record["mask"]) if isinstance(record.get("mask"), list) and record["mask"] else None
        for name, record in annotations.items()
    }

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)

    completed = load_completed(args.out_jsonl, args.output_dir, expected_counts) if args.resume else {}
    names = sorted(name for name in instructions if name not in completed)
    print(f"Skipping {len(completed)} completed images; {len(names)} images remaining.")
    if not names:
        return

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for name in sorted(completed):
            for record in completed[name]:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    torch.manual_seed(args.seed)
    vlm = load_vlm(args.vlm, args.vlm_model_id, args.device, getattr(torch, args.dtype))

    parse_time = locate_time = 0.0
    with open(args.out_jsonl, "a", encoding="utf-8") as out_file:
        for start in tqdm(range(0, len(names), args.batch_size)):
            batch = names[start : start + args.batch_size]
            images = {name: Image.open(os.path.join(args.image_root, name)).convert("RGB") for name in batch}

            tic = time.perf_counter()
            parsed = parse_instructions(vlm, [instructions[name] for name in batch])
            edits = []
            for name, pairs in zip(batch, parsed, strict=True):
                expected = expected_counts[name]
                if expected is not None and len(pairs) != expected:
                    raise ValueError(
                        f"{args.vlm} extracted {len(pairs)} edits for {name}, expected {expected}."
                    )
                for k, (ref, inst) in enumerate(pairs, start=1):
                    edits.append((name, k, ref, inst, len(pairs)))
            toc = time.perf_counter()
            parse_time += toc - tic

            boxes = vlm.iter_locate([images[name] for name, *_ in edits], [ref for _, _, ref, _, _ in edits])
            for (name, k, ref, inst, total), box in zip(edits, boxes, strict=True):
                x1, y1, x2, y2 = to_pixels(box, images[name].size, args.padding)
                crop_name = f"crop_{k:02d}.png"
                crop_dir = os.path.join(args.output_dir, name)
                os.makedirs(crop_dir, exist_ok=True)
                images[name].crop((x1, y1, x2, y2)).save(os.path.join(crop_dir, crop_name))
                record = {
                    "original_image": name,
                    "image": crop_name,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "refer_object": ref,
                    "new_instruction": inst,
                    "num_crops": total,
                }
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_file.flush()
            locate_time += time.perf_counter() - toc

    print(f"per image: parsing {parse_time / len(names):.2f}s, localization {locate_time / len(names):.2f}s")


if __name__ == "__main__":
    main()
