"""
app.py — Visual Reasoning Agent — Gradio Demo

Launches a Gradio Blocks UI for interactive multi-hop visual reasoning.
Deployable to HuggingFace Spaces (free tier) without modifications.

Usage:
    python app.py                         # local dev
    python app.py --share                 # public Gradio link

HF Spaces:
    - Set environment variable SPACE=1 (or just launch as-is)
    - app.py is the Spaces entry point by convention
"""

from __future__ import annotations

import os
import sys
import logging
import argparse
from pathlib import Path

import gradio as gr
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pipeline singleton — loaded once, reused across requests
# ---------------------------------------------------------------------------
_pipeline = None

def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.pipeline import VisualReasoningPipeline
        _pipeline = VisualReasoningPipeline(verbose=True)
    return _pipeline


# ---------------------------------------------------------------------------
# Inference function (called by Gradio)
# ---------------------------------------------------------------------------

def run_inference(
    image: Image.Image,
    question: str,
    show_baseline: bool,
    dry_run_mode: bool,
) -> tuple[Image.Image, str, str, str]:
    """
    Main inference function for Gradio.

    Returns
    -------
    (annotated_image, reasoning_trace_md, final_answer, baseline_comparison)
    """
    from src.visualize import draw_reasoning_chain, format_trace

    if image is None:
        return None, "⚠️ Please upload an image.", "", ""
    if not question.strip():
        return image, "⚠️ Please enter a question.", "", ""

    try:
        pipeline = _get_pipeline()
        result = pipeline.run(image, question, dry_run=dry_run_mode)

        # Annotated image
        annotated = draw_reasoning_chain(image, result)

        # Reasoning trace
        trace_md = format_trace(result, markdown=True)

        # Final answer (highlighted)
        final_answer = f"### ✅ {result.final_answer}"

        # Baseline comparison (optional)
        baseline_md = ""
        if show_baseline:
            try:
                b_result = pipeline.run_baseline(image, question)
                baseline_md = (
                    f"### 🔲 Baseline (single VLM call)\n\n"
                    f"**Answer:** {b_result['answer']}\n\n"
                    f"**Latency:** {b_result['latency_s']:.2f}s\n\n"
                    f"*(No decomposition, no grounding — direct BLIP-2 call)*"
                )
            except Exception as e:
                baseline_md = f"Baseline failed: {e}"

        return annotated, trace_md, final_answer, baseline_md

    except Exception as e:
        logger.exception("Pipeline error")
        return image, f"❌ Pipeline error: {e}", "", ""


# ---------------------------------------------------------------------------
# Example gallery
# ---------------------------------------------------------------------------

EXAMPLES = [
    [
        "assets/example1.jpg",
        "Is the person in the red jacket the one closest to the traffic sign?",
        False,
        False,
    ],
    [
        "assets/example2.jpg",
        "What is the person on the right doing, and could they be a professional?",
        False,
        False,
    ],
    [
        "assets/example3.jpg",
        "Are there more fruits or vegetables on the table, and which group appears fresher?",
        True,
        False,
    ],
]


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="indigo",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    )

    with gr.Blocks(
        theme=theme,
        title="Visual Reasoning Agent",
        css="""
            .reasoning-box { font-size: 0.9rem; line-height: 1.6; }
            .answer-highlight { font-size: 1.4rem; font-weight: 700; padding: 12px; }
            #main-header { text-align: center; padding: 20px 0 10px 0; }
            #main-header h1 { font-size: 2.2rem; background: linear-gradient(135deg, #7c3aed, #4f46e5); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
            .gradio-container { max-width: 1200px; margin: auto; }
            .step-badge { display: inline-block; background: #7c3aed; color: white; border-radius: 50%; width: 22px; height: 22px; text-align: center; line-height: 22px; font-size: 12px; margin-right: 6px; }
        """,
    ) as demo:
        # Header
        gr.HTML("""
        <div id="main-header">
          <h1>🔍 Visual Reasoning Agent</h1>
          <p style="color:#64748b; font-size:1rem; margin-top:4px;">
            Multi-hop visual question answering with explicit grounding & reasoning chains.<br>
            <span style="font-size:0.85rem;">Powered by Qwen2.5-3B · Grounding DINO · BLIP-2 — 100% open weights, no API keys</span>
          </p>
        </div>
        """)

        with gr.Row(equal_height=False):
            # ── Left Column: Inputs ──────────────────────────────────────
            with gr.Column(scale=1, min_width=340):
                gr.Markdown("### 📷 Input")
                image_input = gr.Image(
                    label="Upload Image",
                    type="pil",
                    elem_id="image-upload",
                )
                question_input = gr.Textbox(
                    label="Complex Visual Question",
                    placeholder="e.g. Is the person wearing red the one closest to the exit sign?",
                    lines=3,
                    elem_id="question-input",
                )
                with gr.Row():
                    show_baseline = gr.Checkbox(
                        label="Show baseline comparison",
                        value=False,
                        elem_id="show-baseline",
                    )
                    dry_run_mode = gr.Checkbox(
                        label="Dry run (mock, no GPU)",
                        value=False,
                        elem_id="dry-run",
                    )
                run_btn = gr.Button(
                    "🚀 Run Reasoning Pipeline",
                    variant="primary",
                    elem_id="run-btn",
                    size="lg",
                )
                gr.Markdown(
                    "<small>⚡ First run loads models (~2 min on T4 GPU). Subsequent runs are fast.</small>",
                    elem_id="loading-note",
                )

            # ── Right Column: Outputs ────────────────────────────────────
            with gr.Column(scale=2):
                gr.Markdown("### 🖼️ Annotated Image")
                annotated_output = gr.Image(
                    label="Grounding Visualization",
                    type="pil",
                    elem_id="annotated-image",
                    interactive=False,
                )
                final_answer_output = gr.Markdown(
                    label="Final Answer",
                    elem_classes=["answer-highlight"],
                    elem_id="final-answer",
                )
                with gr.Accordion("📋 Full Reasoning Trace", open=True):
                    trace_output = gr.Markdown(
                        label="Reasoning Trace",
                        elem_classes=["reasoning-box"],
                        elem_id="reasoning-trace",
                    )
                with gr.Accordion("🔲 Baseline Comparison", open=False):
                    baseline_output = gr.Markdown(
                        label="Baseline",
                        elem_id="baseline-output",
                    )

        # ── Examples ────────────────────────────────────────────────────
        gr.Markdown("---\n### 📚 Try an Example")
        gr.Examples(
            examples=EXAMPLES,
            inputs=[image_input, question_input, show_baseline, dry_run_mode],
            outputs=[annotated_output, trace_output, final_answer_output, baseline_output],
            fn=run_inference,
            cache_examples=False,
            label="Example Queries",
        )

        # ── Architecture info ────────────────────────────────────────────
        with gr.Accordion("ℹ️ How it works", open=False):
            gr.Markdown("""
**Pipeline Stages:**

1. **Decompose** — Qwen2.5-3B-Instruct breaks the complex question into 3–5 atomic sub-questions using few-shot prompting.
2. **Ground** — Grounding DINO tiny locates each sub-question's entity in the image (bounding box). BLIP-2 answers each sub-question using the cropped region.
3. **Aggregate** — The LLM receives only the textual observations (never the image) and synthesizes a final answer with an explicit reasoning chain.
4. **Visualize** — Numbered, color-coded bounding boxes are drawn on the image, one per reasoning step.

**Why it's different from a plain VLM call:**
A single BLIP-2/LLaVA call answers from pixels directly. This pipeline builds an *explicit evidence chain* — you can see exactly which region answered which sub-question, and how the final answer was derived.
            """)

        # ── Event wiring ──────────────────────────────────────────────────
        run_btn.click(
            fn=run_inference,
            inputs=[image_input, question_input, show_baseline, dry_run_mode],
            outputs=[annotated_output, trace_output, final_answer_output, baseline_output],
            api_name="run_pipeline",
        )
        question_input.submit(
            fn=run_inference,
            inputs=[image_input, question_input, show_baseline, dry_run_mode],
            outputs=[annotated_output, trace_output, final_answer_output, baseline_output],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--server-name", default="0.0.0.0")
    args = parser.parse_args()

    demo = build_ui()
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )
