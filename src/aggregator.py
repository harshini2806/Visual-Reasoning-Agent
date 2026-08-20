"""
aggregator.py — Reasoning Aggregation Module

Uses the same reasoning LLM (Qwen2.5-3B-Instruct) to synthesize the sub-answers
from the visual grounding step into a final answer with an explicit reasoning chain.

The LLM never sees the image — only the grounded textual facts.
This keeps reasoning interpretable and traceable.

Usage:
    from src.aggregator import Aggregator
    agg = Aggregator(llm=decomposer._model, tokenizer=decomposer._tokenizer)
    result = agg.aggregate(question, grounded_answers)
    # result.final_answer, result.reasoning_chain
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Optional

from src.grounder import GroundedAnswer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class AggregatedResult:
    """Final aggregated result from the reasoning chain."""
    final_answer: str
    reasoning_chain: str          # Short paragraph explaining the logical synthesis
    confidence_note: str = ""     # e.g. "Low confidence — grounding missed 1 step"
    raw_llm_output: str = ""      # For debugging


# ---------------------------------------------------------------------------
# Prompt Builder
# ---------------------------------------------------------------------------

def _build_aggregation_prompt(
    question: str,
    grounded_answers: list[GroundedAnswer],
) -> str:
    """
    Build the synthesis prompt from the original question and grounded sub-answers.
    The LLM receives only facts, not the image.
    """
    lines = [
        "You are a visual reasoning assistant that synthesizes grounded observations into a final answer.",
        "You have been given a complex question and a list of sub-questions with their visual observations.",
        "Use ONLY the observations below to reason step-by-step and give a final answer.",
        "Format your response EXACTLY as:",
        "  Reasoning: <1-3 sentences connecting the observations logically>",
        "  Final Answer: <concise direct answer>",
        "",
        f"Original Question: {question}",
        "",
        "Visual Observations:",
    ]
    for i, ga in enumerate(grounded_answers, 1):
        grounded_note = "" if ga.grounding_success else " [region not found, used full image]"
        lines.append(f"  {i}. Sub-question: {ga.sub_question}")
        lines.append(f"     Observation{grounded_note}: {ga.sub_answer}")

    lines += [
        "",
        "Now synthesize these observations to answer the original question.",
        "Reasoning:",
    ]
    return "\n".join(lines)


def _parse_aggregation_output(raw: str) -> tuple[str, str]:
    """
    Parse LLM output into (reasoning, final_answer).
    Handles cases where the model doesn't follow format exactly.
    """
    reasoning = ""
    final_answer = ""

    # Try structured parse
    r_match = re.search(r"[Rr]easoning[:\s]+(.+?)(?=Final Answer:|$)", raw, re.DOTALL)
    a_match = re.search(r"Final Answer[:\s]+(.+?)$", raw, re.DOTALL | re.IGNORECASE)

    if r_match:
        reasoning = r_match.group(1).strip()
    if a_match:
        final_answer = a_match.group(1).strip().split("\n")[0].strip()

    # Fallback: if format wasn't followed
    if not final_answer:
        # Try last non-empty line
        lines = [l.strip() for l in raw.strip().split("\n") if l.strip()]
        if lines:
            final_answer = lines[-1]
            reasoning = " ".join(lines[:-1]) if len(lines) > 1 else lines[0]

    if not reasoning:
        reasoning = raw.strip()[:300]

    return reasoning, final_answer


# ---------------------------------------------------------------------------
# Aggregator Class
# ---------------------------------------------------------------------------

class Aggregator:
    """
    Synthesizes grounded sub-answers into a final reasoned answer.

    Can reuse the LLM already loaded by Decomposer (avoids double-loading).

    Parameters
    ----------
    model_id : str
        HuggingFace model ID — used only if llm/tokenizer not provided.
    llm : optional
        Pre-loaded CausalLM model (shared with Decomposer).
    tokenizer : optional
        Pre-loaded tokenizer (shared with Decomposer).
    load_in_4bit : bool
        Whether to use 4-bit quantization if loading fresh.
    max_new_tokens : int
        Max tokens for the synthesis response.
    """

    DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        llm=None,
        tokenizer=None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 300,
    ):
        self.model_id = model_id
        self._model = llm
        self._tokenizer = tokenizer
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens

    def _load(self):
        """Lazy-load model if not provided at construction."""
        if self._model is not None:
            return
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        import torch

        logger.info(f"Loading aggregator LLM: {self.model_id}")
        qc = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        ) if self.load_in_4bit else None

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=qc,
            device_map="auto",
            trust_remote_code=True,
        )
        self._model.eval()

    def _compute_confidence_note(self, grounded_answers: list[GroundedAnswer]) -> str:
        """Generate a confidence note based on grounding success rate."""
        total = len(grounded_answers)
        if total == 0:
            return "No sub-questions to evaluate."
        missed = sum(1 for ga in grounded_answers if not ga.grounding_success)
        if missed == 0:
            return f"High confidence — all {total} regions successfully grounded."
        elif missed < total / 2:
            return f"Medium confidence — {missed}/{total} region(s) not found, used full image."
        else:
            return f"Low confidence — {missed}/{total} regions not grounded; answer may be unreliable."

    def aggregate(
        self, question: str, grounded_answers: list[GroundedAnswer]
    ) -> AggregatedResult:
        """
        Synthesize sub-answers into a final answer and reasoning chain.

        Parameters
        ----------
        question : str
            Original complex question.
        grounded_answers : list[GroundedAnswer]
            Output from the Grounder.

        Returns
        -------
        AggregatedResult
        """
        self._load()
        import torch

        if not grounded_answers:
            return AggregatedResult(
                final_answer="No sub-questions were answered.",
                reasoning_chain="The decomposition produced no sub-questions.",
                confidence_note="Low confidence — no evidence gathered.",
            )

        prompt = _build_aggregation_prompt(question, grounded_answers)

        try:
            messages = [
                {"role": "system", "content": "You are a precise visual reasoning assistant."},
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

        new_ids = output_ids[0][input_ids.shape[-1]:]
        raw = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        logger.debug(f"Aggregator raw output:\n{raw}")

        reasoning, final_answer = _parse_aggregation_output(raw)
        confidence_note = self._compute_confidence_note(grounded_answers)

        return AggregatedResult(
            final_answer=final_answer or "Unable to determine",
            reasoning_chain=reasoning,
            confidence_note=confidence_note,
            raw_llm_output=raw,
        )


# ---------------------------------------------------------------------------
# Mock for testing
# ---------------------------------------------------------------------------

class MockAggregator(Aggregator):
    def _load(self): pass

    def aggregate(
        self, question: str, grounded_answers: list[GroundedAnswer]
    ) -> AggregatedResult:
        steps = "; ".join(
            f"Step {ga.step_index+1}: {ga.sub_answer}" for ga in grounded_answers
        )
        return AggregatedResult(
            final_answer="[MOCK FINAL ANSWER]",
            reasoning_chain=f"[MOCK] Based on observations: {steps}",
            confidence_note="Mock mode — no real inference performed.",
        )
