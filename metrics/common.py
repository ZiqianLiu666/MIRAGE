import csv
import json
import math
import os
import re

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

MASK_ALIGNMENT_POLICIES = ["source-frame", "full-frame", "flux2-crop"]
MASK_ALIGNMENT_HELP = (
    "how masks drawn on the source image map onto the edited image: source-frame if the edited image "
    "has the source resolution, full-frame if it shows the whole source frame at another resolution "
    "(MIRAGE, Qwen), flux2-crop for the official FLUX.2 pipelines, which downscale inputs to 1 MP and "
    "center-crop them to multiples of 16"
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_samples(annotations_jsonl, crop_instruction_jsonl):
    """Return (image name, instruction, masks, {edit index: local instruction}) per image."""
    local = {}
    for record in load_jsonl(crop_instruction_jsonl):
        index = int(re.search(r"\d+", record["image"])[0]) - 1
        local.setdefault(record["original_image"], {})[index] = record["new_instruction"].strip()

    samples = []
    for record in load_jsonl(annotations_jsonl):
        name = record["image"]
        masks = record["mask"]
        if isinstance(masks, str):
            # RefEdit stores a single edit's polygons as a JSON string.
            masks = [json.loads(masks)]
        if "instruction_count" in record:
            edits = {i: local[name][i] for i in range(record["instruction_count"])}
        else:
            edits = dict(sorted(local[name].items()))
        samples.append((name, record["editing_instruction"], masks, edits))
    return samples


def select_evaluation_samples(args, samples):
    """Select available image pairs while preserving annotation indices."""
    selected, skipped = [], []
    skip_missing = getattr(args, "skip_missing_edits", False)
    for key, sample in enumerate(samples):
        name = sample[0]
        edited_path = os.path.join(args.edited_image_root, name)
        if skip_missing and not os.path.isfile(edited_path):
            skipped.append(name)
            continue
        selected.append((key, sample))
    return selected, skipped


def polygon_mask(mask, size):
    polygons = mask if isinstance(mask[0], list) else [mask]
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        draw.polygon(polygon, outline=1, fill=1)
    return np.array(canvas)


def project_image(image, size, policy, resample=Image.Resampling.NEAREST):
    if policy == "source-frame":
        return image
    if policy == "full-frame":
        return image if image.size == size else image.resize(size, resample)
    width, height = image.size
    if width * height > 1024 * 1024:
        scale = math.sqrt(1024 * 1024 / (width * height))
        image = image.resize((int(width * scale), int(height * scale)), resample)
    left = (image.width - size[0]) // 2
    top = (image.height - size[1]) // 2
    return image.crop((left, top, left + size[0], top + size[1]))


def project_mask(mask, size, policy):
    return project_image(mask, size, policy, Image.Resampling.NEAREST)


def masked_pair(source, edited, mask, policy):
    source_mask = Image.fromarray(polygon_mask(mask, source.size))
    edited_mask = project_mask(source_mask, edited.size, policy)
    return (
        Image.fromarray(np.array(source) * np.array(source_mask)[:, :, None]),
        Image.fromarray(np.array(edited) * np.array(edited_mask)[:, :, None]),
    )


def _mean(rows, key):
    values = [row[key] for row in rows if key in row]
    return sum(values) / len(values) if values else None


def _overall(metrics):
    return math.sqrt(min(metrics["prompt_following"], metrics["consistency"]) * metrics["perceptual_quality"])


def evaluate(args, score_pq=None, score_sc=None):
    """Score all edited images and write per-edit, per-image, and summary results."""
    samples = load_samples(args.annotations_jsonl, args.crop_instruction_jsonl)
    selected, skipped_images = select_evaluation_samples(args, samples)
    if skipped_images:
        tqdm.write(f"Skipping {len(skipped_images)} missing edited images: {', '.join(skipped_images)}")

    os.makedirs(args.result_dir, exist_ok=True)
    edit_path = os.path.join(args.result_dir, "per_edit_results.jsonl")
    image_path = os.path.join(args.result_dir, "per_image_results.jsonl")

    resume = getattr(args, "resume", False) and os.path.isfile(image_path)
    image_rows = load_jsonl(image_path) if resume else []
    edit_rows = load_jsonl(edit_path) if (resume and os.path.isfile(edit_path)) else []
    done = {row["image"] for row in image_rows}
    if done:
        selected = [(key, sample) for key, sample in selected if sample[0] not in done]
        tqdm.write(f"Resuming: skipping {len(done)} completed images; {len(selected)} remaining.")

    mode = "a" if resume else "w"
    with (
        open(edit_path, mode, encoding="utf-8") as edit_file,
        open(image_path, mode, encoding="utf-8") as image_file,
    ):
        for key, (name, _, masks, edits) in tqdm(selected):
            source = Image.open(os.path.join(args.input_image_root, name)).convert("RGB")
            edited = Image.open(os.path.join(args.edited_image_root, name)).convert("RGB")
            row = {"key": str(key), "image": name, "num_crops": len(edits)}

            if score_pq:
                row["perceptual_quality"], row["PQ_reasoning"] = score_pq(source, edited)
            if score_sc:
                items = [
                    (i, text, *masked_pair(source, edited, masks[i], args.mask_alignment_policy))
                    for i, text in edits.items()
                ]
                scores = score_sc(items)
                rows = []
                for i in edits:
                    prompt_following, consistency, reasoning = scores[i]
                    rows.append(
                        {
                            "key": f"{key}__{i}",
                            "image_key": str(key),
                            "crop_index": i,
                            "prompt_following": prompt_following,
                            "consistency": consistency,
                            "SC_reasoning": reasoning,
                        }
                    )
                    edit_file.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
                edit_file.flush()
                edit_rows += rows
                row["prompt_following"] = _mean(rows, "prompt_following")
                row["consistency"] = _mean(rows, "consistency")
                row["SC_reasoning"] = [r["SC_reasoning"] for r in rows]
            if score_pq and score_sc:
                row["overall"] = _overall(row)

            image_rows.append(row)
            image_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            image_file.flush()

    perceptual_quality = _mean(image_rows, "perceptual_quality")
    summary = {"num_images": len(image_rows), "num_edits": len(edit_rows)}
    if getattr(args, "skip_missing_edits", False):
        summary.update({
            "num_input_images": len(samples),
            "num_skipped_images": len(skipped_images),
            "skipped_images": skipped_images,
        })
    for granularity, rows in (("per_edit", edit_rows), ("per_image", image_rows)):
        metrics = {
            "prompt_following": _mean(rows, "prompt_following"),
            "consistency": _mean(rows, "consistency"),
            "perceptual_quality": perceptual_quality if rows else None,
        }
        metrics["overall"] = None if None in metrics.values() else _overall(metrics)
        rounded = {k: None if v is None else round(v, 4) for k, v in metrics.items()}
        summary[granularity] = {"count": len(rows), **rounded}

    with open(os.path.join(args.result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.result_dir, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        fields = ["granularity", "count", "prompt_following", "consistency", "perceptual_quality", "overall"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for granularity in ("per_edit", "per_image"):
            writer.writerow({"granularity": granularity, **summary[granularity]})
    print(json.dumps(summary, indent=2))
