"""
visualize.py — Visualization Layer

Draws color-coded, numbered bounding boxes on the image for each grounding step,
and formats a Markdown reasoning trace to accompany the annotated image.

Usage:
    from src.visualize import draw_reasoning_chain, format_trace
    annotated = draw_reasoning_chain(image, result)
    trace_md = format_trace(result)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.pipeline import PipelineResult
from src.grounder import GroundedAnswer, BoundingBox

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color palette — one per reasoning step (up to 8 steps)
# RGBA tuples for PIL
# ---------------------------------------------------------------------------
STEP_COLORS = [
    (255,  80,  80, 220),   # 1 — Coral red
    ( 80, 180, 255, 220),   # 2 — Sky blue
    ( 80, 220, 120, 220),   # 3 — Mint green
    (255, 200,  60, 220),   # 4 — Amber
    (200,  80, 255, 220),   # 5 — Violet
    (255, 140,  60, 220),   # 6 — Orange
    ( 60, 220, 220, 220),   # 7 — Teal
    (220, 220,  60, 220),   # 8 — Yellow-green
]

FALLBACK_COLOR = (180, 180, 180, 180)  # grey for ungrounded steps


def _get_color(idx: int) -> tuple[int, int, int, int]:
    """Return RGBA color for step index."""
    return STEP_COLORS[idx % len(STEP_COLORS)]


def _load_font(size: int) -> ImageFont.ImageFont:
    """Try to load a truetype font; fall back to default."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def draw_reasoning_chain(
    image: Image.Image,
    result: PipelineResult,
    box_width: int = 3,
    label_font_size: int = 18,
    label_padding: int = 6,
    min_display_size: tuple[int, int] = (640, 480),
) -> Image.Image:
    """
    Draw numbered, color-coded bounding boxes on the image.

    Each box corresponds to one grounding step. Steps with failed grounding
    get a grey dashed-style border at the image edges.

    Parameters
    ----------
    image : PIL.Image
        Original input image.
    result : PipelineResult
        Full pipeline result containing grounded answers.
    box_width : int
        Border width in pixels.
    label_font_size : int
        Font size for step labels.
    label_padding : int
        Pixel padding inside label background.
    min_display_size : tuple
        If image is smaller, upscale for visibility.

    Returns
    -------
    PIL.Image
        Annotated image (RGBA → RGB for saving).
    """
    # Upscale tiny images
    w, h = image.size
    if w < min_display_size[0] or h < min_display_size[1]:
        scale = max(min_display_size[0] / w, min_display_size[1] / h)
        new_size = (int(w * scale), int(h * scale))
        image = image.resize(new_size, Image.LANCZOS)
        logger.debug(f"Upscaled image from {(w, h)} to {new_size}")

    # Work on RGBA copy for transparency support
    canvas = image.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(label_font_size)

    w, h = canvas.size

    for ga in result.grounded_answers:
        idx = ga.step_index
        color_fill = _get_color(idx)
        color_solid = color_fill[:3]

        if ga.grounding_success and ga.bbox is not None:
            bbox = ga.bbox
            # Scale bbox if image was upscaled
            x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
            # Rescale coordinates if image was resized
            orig_w, orig_h = image.size  # already resized
            # (bbox coords are in original image space; scale them)
            scale_x = orig_w / (w if w > 0 else 1)
            scale_y = orig_h / (h if h > 0 else 1)
            # Actually we need orig_size — recalculate
        else:
            # No grounding: draw a thin border at image margin
            margin = 8 + idx * 4
            x1, y1 = margin, margin
            x2, y2 = w - margin, h - margin

        # Draw filled semi-transparent rectangle border
        for i in range(box_width):
            draw.rectangle(
                [x1 - i, y1 - i, x2 + i, y2 + i],
                outline=color_fill,
            )

        # Label background and text
        label = f" {idx + 1} "
        try:
            bbox_text = font.getbbox(label)
            tw = bbox_text[2] - bbox_text[0]
            th = bbox_text[3] - bbox_text[1]
        except AttributeError:
            tw, th = label_font_size * len(label) // 2, label_font_size

        lx = max(0, x1)
        ly = max(0, y1 - th - label_padding * 2)
        # Draw filled label pill
        draw.rounded_rectangle(
            [lx, ly, lx + tw + label_padding * 2, ly + th + label_padding * 2],
            radius=4,
            fill=(*color_solid, 230),
        )
        draw.text(
            (lx + label_padding, ly + label_padding),
            label,
            fill=(255, 255, 255, 255),
            font=font,
        )

    # Merge overlay onto canvas
    combined = Image.alpha_composite(canvas, overlay)
    return combined.convert("RGB")


def format_trace(result: PipelineResult, markdown: bool = True) -> str:
    """
    Format the reasoning chain as a readable Markdown or plain-text trace.

    Parameters
    ----------
    result : PipelineResult
    markdown : bool
        If True, use Markdown formatting (for Gradio/README display).

    Returns
    -------
    str
    """
    lines: list[str] = []

    if markdown:
        lines.append("## 🔍 Visual Reasoning Trace\n")
        lines.append(f"**Question:** {result.question}\n")
        lines.append("---\n")
        lines.append("### Sub-question Grounding Steps\n")
        for ga in result.grounded_answers:
            icon = "✅" if ga.grounding_success else "⚠️"
            lines.append(
                f"**Step {ga.step_index + 1}** {icon} — *{ga.sub_question}*\n"
            )
            lines.append(f"- 🏷️ Grounded entity: `{ga.noun_phrase}`")
            if ga.grounding_success:
                b = ga.bbox
                lines.append(
                    f"  *(bbox: [{b.x1}, {b.y1}, {b.x2}, {b.y2}], "
                    f"score: {ga.grounding_score:.2f})*"
                )
            else:
                lines.append("  *(region not found — used full image)*")
            lines.append(f"- 💬 Answer: **{ga.sub_answer}**\n")

        lines.append("---\n")
        lines.append("### 🧠 Reasoning Chain\n")
        lines.append(f"{result.reasoning_chain}\n")
        lines.append("---\n")
        lines.append(f"### ✅ Final Answer\n\n**{result.final_answer}**\n")
        lines.append(f"\n*{result.confidence_note}*\n")
        lines.append(f"\n⏱️ `{result.timing_summary()}`")
    else:
        lines.append(f"Question: {result.question}")
        lines.append("")
        for ga in result.grounded_answers:
            status = "[grounded]" if ga.grounding_success else "[full image]"
            lines.append(
                f"Step {ga.step_index + 1} {status}: {ga.sub_question} → {ga.sub_answer}"
            )
        lines.append("")
        lines.append(f"Reasoning: {result.reasoning_chain}")
        lines.append(f"Final Answer: {result.final_answer}")
        lines.append(f"Note: {result.confidence_note}")
        lines.append(f"Timing: {result.timing_summary()}")

    return "\n".join(lines)


def save_visualization(
    image: Image.Image,
    result: PipelineResult,
    output_path: str,
    dpi: int = 150,
) -> None:
    """
    Draw and save the annotated image to disk.

    Parameters
    ----------
    image : PIL.Image
    result : PipelineResult
    output_path : str
        File path to save (e.g. "output.png")
    dpi : int
        DPI for saved image.
    """
    annotated = draw_reasoning_chain(image, result)
    annotated.save(output_path, dpi=(dpi, dpi))
    logger.info(f"Saved annotated image to {output_path}")
