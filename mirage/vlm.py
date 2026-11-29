import json
import math
import re

import torch
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
)

from .geometry import grow


class PresencePenalty(LogitsProcessor):
    """Apply an additive presence penalty to generated tokens, excluding the prompt."""

    def __init__(self, penalty, input_length):
        self.penalty = penalty
        self.input_length = input_length

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.input_length :]
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, generated, True)
        return scores - seen.to(scores.dtype) * self.penalty


def _extract_json(text):
    fenced = re.search(r"```(?:json\b)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return json.loads(fenced[1].strip())
    match = re.search(r"[\[{]", text)
    if not match:
        raise ValueError(f"No JSON found in VLM response: {text!r}")
    data, _ = json.JSONDecoder().raw_decode(text, match.start())
    return data


def _grounding_box(values, yx=False):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"Expected 4 box coordinates, got {values!r}")
    a, b, c, d = map(float, values)
    if not all(math.isfinite(v) and 0 <= v <= 1000 for v in (a, b, c, d)) or c <= a or d <= b:
        raise ValueError(f"Invalid bounding box: {values!r}")
    return [b, a, d, c] if yx else [a, b, c, d]


def _parse_grounding_boxes(text, yx=False):
    data = _extract_json(text)
    if isinstance(data, list) and data and not isinstance(data[0], dict):
        return [_grounding_box(data, yx=yx)]

    items = data if isinstance(data, list) else [data]
    boxes = []
    for item in items:
        if "box_2d" in item:
            boxes.append(_grounding_box(item["box_2d"], yx=True))
        elif "bbox_2d" in item:
            boxes.append(_grounding_box(item["bbox_2d"], yx=False))
        else:
            raise ValueError(f"Missing box_2d/bbox_2d in detection: {item!r}")
    return boxes


def to_pixels(box, size, padding=0, min_size=1):
    width, height = size
    x1, y1, x2, y2 = (
        int(round(max(0.0, min(v, 1000.0)) / 1000.0 * total)) for v, total in zip(box, (width, height, width, height))
    )
    x1 = max(0, min(x1 - padding, width - 1))
    y1 = max(0, min(y1 - padding, height - 1))
    x2 = max(0, min(x2 + padding, width))
    y2 = max(0, min(y2 + padding, height))
    x1, x2 = grow(x1, x2, min_size, width)
    y1, y2 = grow(y1, y2, min_size, height)
    return x1, y1, x2, y2


def _locate_prompt(refer_object, box_key, yx):
    coordinates = "[y_min, x_min, y_max, x_max]" if yx else "[x_min, y_min, x_max, y_max]"
    order = "top, left, bottom, right" if yx else "left, top, right, bottom"
    return (
        f"Detect and locate the single visible target described by '{refer_object}'. "
        "For a part or attribute, locate that region only and use the parent to identify the instance. "
        "Spatial relations such as 'to the right of' describe separate objects, not parts. "
        "If several similar instances are present, use all spatial and relational "
        "qualifiers in the phrase to choose exactly one. "
        "The bounding box should cover the complete visible target, without cutting "
        "off visible parts, while excluding unrelated neighboring objects. "
        "Output a JSON array with exactly one object in this format: "
        f'[{{"{box_key}": {coordinates}, "label": "target"}}]. '
        f"Use normalized coordinates from 0 to 1000 in this order: {order}. "
        "Return [] if the target is not visible. "
        "Output JSON only, without Markdown or explanation."
    )


class VLM:
    template_kwargs = {"enable_thinking": False}
    generation_tokens = 2048
    generation_kwargs = {"do_sample": False, "num_beams": 1}
    box_key = "bbox_2d"
    box_yx = False

    def __init__(self, model_id, device, dtype):
        self.device = device
        self.model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype, device_map=device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, padding_side="left")
        self.pad_token_id = self.processor.tokenizer.pad_token_id

    def chat(self, batch, max_new_tokens=None):
        inputs = self.processor.apply_chat_template(
            batch,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            processor_kwargs={"padding": True},
            **self.template_kwargs,
        ).to(self.device)
        settings = dict(self.generation_kwargs)
        presence_penalty = settings.pop("presence_penalty", 0.0)
        input_length = inputs["input_ids"].shape[1]
        if presence_penalty:
            settings["logits_processor"] = LogitsProcessorList([PresencePenalty(presence_penalty, input_length)])
        output = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.generation_tokens,
            pad_token_id=self.pad_token_id,
            **settings,
        )
        generated = output[:, input_length:]
        return self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def grounding_messages(self, image, phrase):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": _locate_prompt(phrase, self.box_key, self.box_yx)},
                ],
            },
        ]

    def iter_locate(self, images, phrases):
        batch = [self.grounding_messages(image, phrase) for image, phrase in zip(images, phrases, strict=True)]
        if not batch:
            return
        for phrase, text in zip(phrases, self.chat(batch), strict=True):
            found = _parse_grounding_boxes(text, yx=self.box_yx)
            if len(found) != 1:
                raise ValueError(
                    f"{type(self).__name__} returned {len(found)} boxes for {phrase!r}. Raw response: {text!r}"
                )
            yield found[0]

    def locate(self, images, phrases):
        return list(self.iter_locate(images, phrases))


class Qwen35(VLM):
    # Official non-thinking general-task profile, for text and images.
    generation_tokens = 32768
    generation_kwargs = {
        "do_sample": True, "num_beams": 1, "temperature": 0.7,
        "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 1.5,
    }


class Gemma4(VLM):
    box_key = "box_2d"
    box_yx = True
    generation_kwargs = {
        "do_sample": True, "num_beams": 1, "temperature": 1.0,
        "top_p": 0.95, "top_k": 64, "repetition_penalty": 1.0,
    }

    def __init__(self, model_id, device, dtype):
        super().__init__(model_id, device, dtype)
        self.processor.image_processor.max_soft_tokens = 1120


BACKENDS = {
    "qwen35": (Qwen35, "Qwen/Qwen3.5-9B"),
    "gemma4": (Gemma4, "google/gemma-4-12B-it"),
}


def load_vlm(name, model_id=None, device="cuda", dtype=torch.bfloat16):
    cls, default_id = BACKENDS[name]
    return cls(model_id or default_id, device, dtype)


def parse_instructions(vlm, instructions):
    system_prompt = """
        You are an information extraction engine for fine-grained grounding in image editing.
        Given an instruction containing one or multiple edits, extract TWO aligned lists: {"Refer_object":[...], "New_edit_instruction":[...]}
        Refer_object:
        - The EXACT visual region to edit.
        - Use the MOST specific referring phrase.
        - Prefer parts/attributes over whole objects.
        - Preserve spatial or relational qualifiers.
        - MUST be a contiguous text span copied from input.
        - MUST refer to something that ALREADY EXISTS in the image.
        - For an ADD edit ("add X to/on/in front of Y"), Refer_object MUST
          be Y (the existing anchor), NEVER X (the object being added,
          since it is not yet in the image and cannot be grounded).
        Do NOT:
        - Generalize or summarize.
        - Collapse to only the object name.

        Counting rule:
        - The instruction is a sequence of atomic edits, usually joined by "and".
        - Output EXACTLY ONE (Refer_object, New_edit_instruction) pair per atomic edit.
        - NEVER split one atomic edit into two pairs, and NEVER merge two
          atomic edits into one pair.

        New_edit_instruction:
        - A complete, self-contained imperative, understandable on its own
          without Refer_object. Never a fragment.
        - Keep the edit action AND the head noun of Refer_object, together with
          the modifiers that describe the object itself: colour, pattern,
          material, size, breed, posture ("long-haired gray cat",
          "black-and-white calico cat", "orange cushion", "seated passenger").
          The region an instruction is applied to often contains more than one
          object of the same kind, and these modifiers are what tells them
          apart. They stay true inside that region, so they are never dropped.
        - Drop only the localizing part of Refer_object: ordinals, positions
          and relations to other objects ("leftmost", "second from the right",
          "in the center", "beneath the middle dog"). Those describe the whole
          image and are false inside the region this instruction is applied to.
        - Rewrite minimally for clarity.
        Rules:
        - Output ONE-LINE valid JSON only.
        - No explanation or markdown.
        - Always choose the most localized editable region.

        Example:
        Input: Change the leftmost bird's feathers to soft down feathers, and add a glass of wine in front of the man sitting on the right side of the image, and remove the first penguin from the left, and replace the kite shaped like a butterfly with a kite shaped like a dragon, and make the texture of the second bird from the right smooth and reflective.
        Output: {"Refer_object":["leftmost bird's feathers", "man sitting on the right side of the image", "first penguin from the left", "kite shaped like a butterfly", "second bird from the right"],
        "New_edit_instruction":["Change the bird's feathers to soft down feathers", "add a glass of wine in front of the man sitting", "remove the penguin", "replace the kite shaped like a butterfly with a kite shaped like a dragon", "make the texture of the bird smooth and reflective"]}

        Now process the user input.
    """
    if not instructions:
        return []
    batch = [
        [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": f"Input: <<<{instruction}>>>\nOutput:"}]},
        ]
        for instruction in instructions
    ]
    parsed = []
    for text in vlm.chat(batch):
        data = _extract_json(text)
        refs, edits = data["Refer_object"], data["New_edit_instruction"]
        # Some models emit a scalar string instead of a one-element list.
        refs = [refs] if isinstance(refs, str) else refs
        edits = [edits] if isinstance(edits, str) else edits
        parsed.append([(ref.strip(), inst.strip()) for ref, inst in zip(refs, edits, strict=True)])
    return parsed
