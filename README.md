# Visual Reasoning Agent 🔍

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/visual-reasoning-agent/blob/main/notebooks/colab_demo.ipynb)
[![HuggingFace Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/YOUR_USERNAME/visual-reasoning-agent)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Multi-hop visual question answering with explicit grounding and interpretable reasoning chains.**  
> 100% open weights · No API keys · Runs free on Google Colab T4 GPU.

---

## What it does

A plain VLM call answers *"Is the person in the red shirt the driver?"* by guessing from pixels.  
This pipeline:

1. **Decomposes** the question into atomic sub-questions (`Qwen2.5-3B-Instruct`)
2. **Grounds** each sub-question — finds *where* in the image it's relevant (bounding box via **Grounding DINO tiny**) and *answers* it (**BLIP-2**)
3. **Aggregates** sub-answers into a final answer with an explicit reasoning chain (LLM, never sees the image again)
4. **Visualizes** the chain — numbered, color-coded boxes on the image, aligned with the text trace

You can **see** the reasoning — which makes it auditable, debuggable, and demo-worthy.

---

## Architecture

```
                 ┌─────────────────────────────────────────────┐
  Image + Q ──▶  │          Visual Reasoning Agent              │
                 │                                               │
                 │  ┌─────────────┐                             │
                 │  │  Decomposer │  Qwen2.5-3B (4-bit)         │
                 │  │  Q → [q1,   │  Few-shot prompted           │
                 │  │   q2, q3]   │                             │
                 │  └──────┬──────┘                             │
                 │         │ sub-questions                       │
                 │  ┌──────▼──────────────────┐                │
                 │  │     Grounder            │                 │
                 │  │  ┌──────────────────┐   │                │
                 │  │  │ Grounding DINO   │   │  bbox per q    │
                 │  │  │ (noun → bbox)    │   │                │
                 │  │  └──────────────────┘   │                │
                 │  │  ┌──────────────────┐   │                │
                 │  │  │ BLIP-2 (8-bit)   │   │  answer per q  │
                 │  │  │ (crop + q → ans) │   │                │
                 │  │  └──────────────────┘   │                │
                 │  └──────────┬───────────────┘               │
                 │             │ (q_i, ans_i, bbox_i)           │
                 │  ┌──────────▼──────────┐                    │
                 │  │    Aggregator       │  Qwen2.5-3B        │
                 │  │  (facts → answer   │  (shared weights)   │
                 │  │   + reasoning chain)│                    │
                 │  └──────────┬──────────┘                    │
                 │             │                               │
                 └─────────────┼───────────────────────────────┘
                               │
                 Annotated image + Reasoning trace + Final answer
```

---

## Results

| Metric | Baseline (BLIP-2) | Pipeline | Delta |
|---|---|---|---|
| Exact Match Acc | — | — | — |
| Soft Accuracy (Token F1) | — | — | — |
| Avg Latency (s) | — | — | — |

> Run `python eval/run_eval.py --n 100` (with GPU) to fill this table.

---

## Quick Start

### Option A — Google Colab (recommended, free T4 GPU)

Click the Colab badge above. All setup is inside the notebook.

### Option B — Local (requires CUDA GPU)

```bash
git clone https://github.com/YOUR_USERNAME/visual-reasoning-agent
cd visual-reasoning-agent

pip install -r requirements.txt

# Run the Gradio demo
python app.py

# Or run a single query
python - <<'EOF'
from PIL import Image
from src.pipeline import VisualReasoningPipeline
from src.visualize import draw_reasoning_chain, format_trace

pipe = VisualReasoningPipeline()
image = Image.open("assets/example1.jpg")
result = pipe.run(image, "Is the person in red the one nearest to the exit?")
print(format_trace(result, markdown=False))
draw_reasoning_chain(image, result).save("output.png")
EOF
```

### Option C — Dry run (no GPU, for code inspection)

```bash
python - <<'EOF'
from PIL import Image
from src.pipeline import VisualReasoningPipeline
from src.visualize import format_trace

pipe = VisualReasoningPipeline()
image = Image.new("RGB", (640, 480), color=(100, 150, 200))
result = pipe.run(image, "Is the tall building on the left or right?", dry_run=True)
print(format_trace(result, markdown=False))
EOF
```

---

## Repo Structure

```
visual-reasoning-agent/
├── README.md
├── requirements.txt
├── src/
│   ├── decomposer.py       # question → sub-questions (Qwen2.5-3B)
│   ├── grounder.py         # sub-question → bbox + sub-answer (GDINO + BLIP-2)
│   ├── aggregator.py       # sub-answers → final answer + chain (Qwen2.5-3B)
│   ├── pipeline.py         # orchestrates the above; tracks timing
│   └── visualize.py        # draws boxes + formats trace
├── app.py                  # Gradio demo (HF Spaces compatible)
├── eval/
│   ├── run_eval.py         # baseline vs. pipeline on A-OKVQA/GQA
│   └── results.json        # populated after running eval
├── notebooks/
│   └── colab_demo.ipynb    # one-click Colab (GPU included)
└── assets/
    ├── architecture.png    # pipeline diagram
    └── demo.gif            # screen-recorded demo
```

---

## Model Details

| Component | Model | Size | Quantization | VRAM |
|---|---|---|---|---|
| Reasoning LLM | Qwen2.5-3B-Instruct | 3B | 4-bit NF4 | ~2.5 GB |
| Visual Grounding | Grounding DINO tiny | ~174M | none | ~0.7 GB |
| Visual QA | BLIP-2 (OPT-2.7B) | 2.7B | 8-bit | ~4.5 GB |
| **Total** | | | | **~7.7 GB** |

> Fits comfortably on a free Colab T4 GPU (15 GB VRAM).

---

## Evaluation

```bash
# Full 100-example eval on A-OKVQA validation set
python eval/run_eval.py --n 100 --dataset aokvqa --output eval/results.json

# Quick 10-example sanity check
python eval/run_eval.py --n 10 --dataset aokvqa
```

---

## Design Decisions

**Why share the LLM between Decomposer and Aggregator?**  
Loading two separate 3B models would consume ~5 GB VRAM unnecessarily. The pipeline passes model handles at initialization, so both stages share the same 4-bit weights.

**Why BLIP-2 over LLaVA-1.5?**  
BLIP-2 (OPT-2.7B) loads in ~4.5 GB at 8-bit vs. LLaVA-1.5-7B at ~7 GB, leaving more headroom for Grounding DINO and the reasoning LLM on a shared GPU. LLaVA-1.5 is available as `grounder_model_id` parameter if you have more VRAM.

**Why Grounding DINO tiny over full?**  
The tiny variant runs in ~0.7 GB and achieves near-equivalent accuracy on the noun phrases generated by our LLM. The full model would push total VRAM to ~13 GB, leaving no margin on a free T4.

---

## Failure Cases & Honest Analysis

This system can fail in predictable ways:
- **Over-decomposition**: Simple yes/no questions get split into 4+ sub-questions unnecessarily, each adding latency and potential error.
- **Grounding misfire**: Grounding DINO may return a bounding box for the wrong object if the noun phrase is ambiguous (e.g., "the person" in a crowded scene).
- **LLM format sensitivity**: The 3B model occasionally ignores the output format; the parser handles this defensively but may degrade.
- **Compounding errors**: Wrong sub-answer → wrong reasoning chain → wrong final answer, with no feedback loop to correct.

See `eval/results.json` for the full per-example breakdown after running evaluation.

---

## License

MIT. Models are subject to their respective HuggingFace licenses (Qwen2.5: Apache 2.0, BLIP-2: BSD-3, Grounding DINO: Apache 2.0).
