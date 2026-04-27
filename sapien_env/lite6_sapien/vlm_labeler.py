"""GPT-4o based labeler that names existing geometric detections.

Pipeline:
  1. We already have a list of `Detection` records from `detection.py`
     (geometric centroid + image bbox + tight SAM mask).
  2. Render the rgb frame with each bbox numbered 0..N-1.
  3. Send that annotated frame + a short prompt to GPT-4o, asking for a
     JSON list mapping each box id to an English label
     ("red mug", "small white cup", ...).
  4. Update each Detection's `label` with the VLM's answer.

The GPT call is opt-in:
  - If `OPENAI_API_KEY` isn't set, `label_with_gpt()` returns the
    detections unchanged and the caller carries on.
  - The `openai` SDK is imported lazily so this module can be loaded
    without side effects in environments that don't have it installed.

Cost: roughly $0.005 per scene capture (one image, ~50 output tokens).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .detection import Detection


GPT_MODEL = "gpt-4o-mini"             # ~10x cheaper than gpt-4o, plenty for this task
PROMPT = (
    "You are labeling objects in a robot workspace photo. Each object "
    "I want labeled has a yellow box drawn around it with an integer id "
    "in the top-left corner of the box. For each id, return a short "
    "English label (2-4 words) that describes the object's color and "
    "type, like 'red mug' or 'small white cup'. Reply with JSON only, "
    "no prose, in the form {\"0\": \"label\", \"1\": \"label\", ...}."
)


def gpt_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _annotate(rgb: np.ndarray, detections: Sequence[Detection]) -> bytes:
    """Draw numbered yellow boxes and return PNG-encoded bytes."""
    img = rgb.copy()
    for i, d in enumerate(detections):
        x0, y0, x1, y1 = d.image_bbox
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 0), 4)
        cv2.putText(img, str(i), (x0 + 6, y0 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 0), 4)
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def _parse_response(text: str) -> dict[int, str]:
    """Extract a {id: label} dict from GPT's reply, even if wrapped in prose."""
    # Strip ``` fences if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    text = text.strip()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: find the first {...} block.
        brace = re.search(r"\{[^{}]*\}", text, re.S)
        if not brace:
            return {}
        raw = json.loads(brace.group(0))
    return {int(k): str(v).strip() for k, v in raw.items()}


def label_with_gpt(rgb: np.ndarray, detections: Sequence[Detection],
                    model: str = GPT_MODEL) -> list[Detection]:
    """Return a new list of Detections with labels overwritten by GPT.

    If the OpenAI key isn't set or the call fails, returns the input
    list unchanged.
    """
    if not detections:
        return list(detections)
    if not gpt_available():
        print("[vlm] OPENAI_API_KEY not set — skipping GPT labeling", flush=True)
        return list(detections)

    try:
        from openai import OpenAI
        client = OpenAI()

        png = _annotate(rgb, detections)
        b64 = base64.b64encode(png).decode("ascii")
        rsp = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{b64}"
                    }},
                ],
            }],
            max_tokens=200,
            temperature=0.0,
        )
        text = rsp.choices[0].message.content or ""
    except Exception as e:
        print(f"[vlm] GPT call failed: {e}", flush=True)
        return list(detections)

    mapping = _parse_response(text)
    out = []
    for i, d in enumerate(detections):
        new_label = mapping.get(i, d.label)
        out.append(Detection(
            label=new_label, kind=d.kind,
            world_xyz=d.world_xyz, world_extents=d.world_extents,
            image_bbox=d.image_bbox, image_mask=d.image_mask,
        ))
    return out
