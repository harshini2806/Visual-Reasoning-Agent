"""
decomposer.py — Question Decomposition Module

Uses Qwen2.5-3B-Instruct (4-bit quantized) to break a complex visual question
into a numbered list of atomic sub-questions that can each be answered by
inspecting a specific region of the image.

Usage:
    from src.decomposer import Decomposer
    d = Decomposer()
    sub_qs = d.decompose("Is the person wearing the red shirt the one driving the car?")
    # -> ["What color shirt is the person wearing?",
    #     "Where is the person relative to the steering wheel?",
    #     "Is there someone in the driver's seat?"]
"""

from __future__ import annotations

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Few-shot examples — 4 types: spatial, counting, comparison, inference
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    {
        "question": "Is the taller building on the left or the right side of the street?",
        "sub_questions": [
            "Which building is on the left side of the street?",
            "Which building is on the right side of the street?",
            "Which of the two buildings is taller?",
        ],
    },
    {
        "question": "How many people are wearing hats, and are they adults or children?",
        "sub_questions": [
            "How many people are visible in the scene?",
            "How many people are wearing hats?",
            "Do the hat-wearing people appear to be adults or children?",
        ],
    },
    {
        "question": "Is the food on the table healthier than what the person is eating?",
        "sub_questions": [
            "What food items are visible on the table?",
            "What is the person currently eating or holding?",
            "Comparing the two, which appears healthier?",
        ],
    },
    {
        "question": "Could the vehicle parked here legally do so given the signs?",
        "sub_questions": [
            "What type of vehicle is parked in the scene?",
            "What do the nearby street signs say?",
            "Is the vehicle's parking location consistent with the sign rules?",
        ],
    },
]


def _build_few_shot_prompt(question: str) -> str:
    """Build the decomposition prompt with few-shot examples."""
    lines = [
        "You are a visual question decomposition assistant.",
        "Break complex visual questions into simple, atomic sub-questions.",
        "Each sub-question should be answerable by looking at one specific part of the image.",
        "Output ONLY a numbered list. No explanation, no extra text.",
        "",
    ]
    for ex in FEW_SHOT_EXAMPLES:
        lines.append(f"Question: {ex['question']}")
        lines.append("Sub-questions:")
        for i, sq in enumerate(ex["sub_questions"], 1):
            lines.append(f"  {i}. {sq}")
        lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Sub-questions:")
    return "\n".join(lines)


def _parse_sub_questions(raw: str) -> list[str]:
    """
    Parse the LLM's output into a clean list of sub-questions.
    Handles both 'N. text' and '- text' bullet formats defensively.
    """
    lines = raw.strip().split("\n")
    result: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Match numbered (1. 2. etc.) or bullet (- *)
        m = re.match(r"^[\d]+[.)]\s*(.+)$", line)
        if m:
            result.append(m.group(1).strip())
            continue
        m = re.match(r"^[-*•]\s*(.+)$", line)
        if m:
            result.append(m.group(1).strip())
            continue
        # If it looks like plain text and we have nothing yet, treat as item
        if not result and len(line) > 10:
            result.append(line)
    return result if result else [raw.strip()]


class Decomposer:
    """
    Wraps a quantized Qwen2.5-3B-Instruct model for question decomposition.

    Parameters
    ----------
    model_id : str
        HuggingFace model ID.
    load_in_4bit : bool
        Use bitsandbytes 4-bit quantization (requires GPU).
    device_map : str
        Device map for model placement.
    max_new_tokens : int
        Max tokens to generate for the sub-question list.
    """

    DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
    FALLBACK_MODEL = "microsoft/Phi-3-mini-4k-instruct"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        max_new_tokens: int = 256,
    ):
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.device_map = device_map
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load the model and tokenizer on first use."""
        if self._model is not None:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
            import torch

            logger.info(f"Loading decomposer model: {self.model_id}")
            quantization_config = None
            if self.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=quantization_config,
                device_map=self.device_map,
                trust_remote_code=True,
            )
            self._model.eval()
            logger.info("Decomposer model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load {self.model_id}: {e}")
            raise

    def decompose(self, question: str, max_sub_questions: int = 5) -> list[str]:
        """
        Decompose a complex visual question into atomic sub-questions.

        Parameters
        ----------
        question : str
            The complex visual question.
        max_sub_questions : int
            Cap on number of sub-questions returned.

        Returns
        -------
        list[str]
            List of atomic sub-questions.
        """
        self._load()
        import torch

        prompt = _build_few_shot_prompt(question)

        # Build chat-style messages if tokenizer supports apply_chat_template
        try:
            messages = [
                {"role": "system", "content": "You are a precise visual question decomposition assistant."},
                {"role": "user", "content": prompt},
            ]
            res = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(res, torch.Tensor):
                input_ids = res.to(self._model.device)
            elif isinstance(res, dict) or hasattr(res, "data"):
                input_ids = res["input_ids"].to(self._model.device)
            else:
                input_ids = torch.tensor(res).unsqueeze(0).to(self._model.device)
        except Exception:
            # Fallback: plain tokenization
            input_ids = self._tokenizer(prompt, return_tensors="pt")["input_ids"].to(
                self._model.device
            )

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        new_ids = output_ids[0][input_ids.shape[-1]:]
        raw = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        logger.debug(f"Decomposer raw output:\n{raw}")

        sub_qs = _parse_sub_questions(raw)
        return sub_qs[:max_sub_questions]

    def unload(self):
        """Free GPU memory when done."""
        if self._model is not None:
            import gc, torch
            del self._model
            self._model = None
            gc.collect()
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Dry-run / mock for testing without GPU
# ---------------------------------------------------------------------------
class MockDecomposer(Decomposer):
    """Returns canned sub-questions for testing without a GPU."""

    def _load(self):
        pass  # no-op

    def decompose(self, question: str, max_sub_questions: int = 5) -> list[str]:
        return [
            f"[MOCK] What objects are visible related to: '{question[:40]}'?",
            "[MOCK] What spatial relationships exist between the objects?",
            "[MOCK] What can be inferred from those relationships?",
        ][:max_sub_questions]
