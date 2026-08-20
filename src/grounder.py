"""
grounder.py — Visual Grounding + Sub-Question Answering Module

Two responsibilities:
  1. Grounding DINO tiny  → given a noun phrase, returns a bounding box on the image
  2. BLIP-2               → given the full image + cropped region, answers a sub-question

Usage:
    from src.grounder import Grounder
    g = Grounder()
    results = g.ground_and_answer(image, sub_questions)
    # results: list[GroundedAnswer]
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class BoundingBox:
    """Bounding box in pixel coordinates (x1, y1, x2, y2)."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def crop(self, image: Image.Image, padding: int = 20) -> Image.Image:
        """Crop the image to this bounding box with optional padding."""
        w, h = image.size
        x1 = max(0, self.x1 - padding)
        y1 = max(0, self.y1 - padding)
        x2 = min(w, self.x2 + padding)
        y2 = min(h, self.y2 + padding)
        return image.crop((x1, y1, x2, y2))


@dataclass
class GroundedAnswer:
    """Complete result for one sub-question."""
    sub_question: str
    noun_phrase: str
    sub_answer: str
    bbox: Optional[BoundingBox] = None
    grounding_score: float = 0.0
    grounding_success: bool = False
    step_index: int = 0
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Noun phrase extraction helpers
# ---------------------------------------------------------------------------

# Simple regex patterns for common question structures
_NOUN_PHRASE_PATTERNS = [
    r"(?:What|Which|Where is|Who is|What color is) (?:the |a |an )?([\w\s]+?)(?:\?|$| in | on | of | at | near )",
    r"(?:Is (?:the|a|an) )([\w\s]+?)(?:\s+(?:on|in|at|near|under|above|behind|next to)|\?|$)",
    r"(?:How many )([\w\s]+?)(?:\s+are|\?|$)",
    r"(?:the )([\w\s]{3,30})(?:\s+(?:on|in|at|near|is|are|wearing|holding))",
]


def _extract_noun_phrase_regex(sub_question: str) -> str:
    """Fast regex-based noun phrase extraction as a fallback."""
    for pattern in _NOUN_PHRASE_PATTERNS:
        m = re.search(pattern, sub_question, re.IGNORECASE)
        if m:
            phrase = m.group(1).strip()
            if len(phrase.split()) >= 1:
                return phrase
    # Ultimate fallback: take the longest noun-like span
    words = sub_question.lower().replace("?", "").split()
    stop = {"what", "where", "which", "who", "how", "is", "are", "the", "a", "an", "does"}
    content = [w for w in words if w not in stop]
    return " ".join(content[:4]) if content else sub_question[:30]


def extract_noun_phrase(sub_question: str, llm=None, tokenizer=None) -> str:
    """
    Extract the key noun phrase from a sub-question for visual grounding.

    Tries LLM extraction first (if model provided), falls back to regex.
    """
    if llm is not None and tokenizer is not None:
        try:
            import torch
            prompt = (
                "Extract the main visual entity (noun phrase) from this question. "
                "Output ONLY the noun phrase, nothing else.\n"
                f"Question: {sub_question}\nNoun phrase:"
            )
            raw_inputs = tokenizer(prompt, return_tensors="pt")
            input_ids = raw_inputs["input_ids"].to(llm.device)
            with torch.no_grad():
                out = llm.generate(
                    input_ids,
                    max_new_tokens=15,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_ids = out[0][input_ids.shape[-1]:]
            phrase = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            # Sanity: reject if too long or empty
            if 1 <= len(phrase.split()) <= 6:
                return phrase
        except Exception as e:
            logger.debug(f"LLM noun extraction failed: {e}")
    return _extract_noun_phrase_regex(sub_question)


# ---------------------------------------------------------------------------
# Grounder class
# ---------------------------------------------------------------------------

class Grounder:
    """
    Combines Grounding DINO (bbox prediction) and BLIP-2 (VQA) to answer
    each sub-question with a grounded, localized response.

    Parameters
    ----------
    vlm_model_id : str
        HuggingFace model ID for the VLM (BLIP-2 or LLaVA).
    gdino_model_id : str
        HuggingFace model ID for Grounding DINO.
    load_in_8bit : bool
        Use bitsandbytes 8-bit quantization for VLM.
    box_threshold : float
        Minimum confidence threshold for Grounding DINO detections.
    text_threshold : float
        Token-level text threshold for Grounding DINO.
    crop_padding : int
        Padding in pixels around the detected bounding box when cropping.
    llm : optional
        Reuse the reasoning LLM for noun phrase extraction.
    llm_tokenizer : optional
        Tokenizer for the reused LLM.
    """

    DEFAULT_VLM = "Salesforce/blip2-opt-2.7b"
    DEFAULT_GDINO = "IDEA-Research/grounding-dino-tiny"

    def __init__(
        self,
        vlm_model_id: str = DEFAULT_VLM,
        gdino_model_id: str = DEFAULT_GDINO,
        load_in_8bit: bool = True,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        crop_padding: int = 20,
        llm=None,
        llm_tokenizer=None,
    ):
        self.vlm_model_id = vlm_model_id
        self.gdino_model_id = gdino_model_id
        self.load_in_8bit = load_in_8bit
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.crop_padding = crop_padding
        self.llm = llm
        self.llm_tokenizer = llm_tokenizer
        self._vlm = None
        self._vlm_processor = None
        self._gdino = None
        self._gdino_processor = None

    # ------------------------------------------------------------------
    # Lazy loaders
    # ------------------------------------------------------------------

    def _load_vlm(self):
        if self._vlm is not None:
            return
        import torch
        from transformers import (
            AutoProcessor,
            Blip2ForConditionalGeneration,
            BitsAndBytesConfig,
        )
        logger.info(f"Loading VLM: {self.vlm_model_id}")
        quantization_config = None
        if self.load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        self._vlm_processor = AutoProcessor.from_pretrained(self.vlm_model_id)
        self._vlm = Blip2ForConditionalGeneration.from_pretrained(
            self.vlm_model_id,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.float16 if not self.load_in_8bit else None,
        )
        self._vlm.eval()
        logger.info("VLM loaded.")

    def _load_gdino(self):
        if self._gdino is not None:
            return
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        logger.info(f"Loading Grounding DINO: {self.gdino_model_id}")
        self._gdino_processor = AutoProcessor.from_pretrained(self.gdino_model_id)
        self._gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.gdino_model_id
        )
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._gdino = self._gdino.to(device)
        self._gdino.eval()
        logger.info("Grounding DINO loaded.")

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def _run_gdino(self, image: Image.Image, phrase: str) -> Optional[BoundingBox]:
        """
        Run Grounding DINO to get the best-scoring bounding box for `phrase`.
        Returns None if nothing is detected above threshold.
        """
        try:
            import torch
            self._load_gdino()
            # GDINO expects a period-terminated text prompt
            text = phrase.rstrip(".") + "."
            raw_inputs = self._gdino_processor(
                images=image, text=text, return_tensors="pt"
            )
            # Move tensors individually — avoids BatchEncoding.to() shape bug
            device = self._gdino.device
            inputs = {k: v.to(device) for k, v in raw_inputs.items()}

            with torch.no_grad():
                outputs = self._gdino(**inputs)

            try:
                results = self._gdino_processor.post_process_grounded_object_detection(
                    outputs,
                    raw_inputs.input_ids,
                    box_threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    target_sizes=[image.size[::-1]],  # (height, width)
                )[0]
            except TypeError:
                results = self._gdino_processor.post_process_grounded_object_detection(
                    outputs,
                    input_ids=raw_inputs.input_ids,
                    threshold=self.box_threshold,
                    text_threshold=self.text_threshold,
                    target_sizes=[image.size[::-1]],  # (height, width)
                )[0]

            if len(results["boxes"]) == 0:
                return None, 0.0

            # Pick best-scoring box
            scores = results["scores"].cpu().tolist()
            boxes = results["boxes"].cpu().tolist()
            best_idx = scores.index(max(scores))
            x1, y1, x2, y2 = [int(v) for v in boxes[best_idx]]
            return BoundingBox(x1, y1, x2, y2), max(scores)
        except Exception as e:
            logger.warning(f"Grounding DINO failed for '{phrase}': {e}")
            return None, 0.0

    def _run_vlm(
        self, image: Image.Image, sub_question: str, crop: Optional[Image.Image] = None
    ) -> str:
        """
        Answer `sub_question` using BLIP-2.
        Passes both the full image and (if available) the cropped region.
        Uses the cropped region as the primary context image.
        """
        try:
            import torch
            self._load_vlm()
            ctx_image = crop if crop is not None else image
            prompt = f"Question: {sub_question} Answer:"
            raw_inputs = self._vlm_processor(
                images=ctx_image, text=prompt, return_tensors="pt"
            )
            # Move tensors individually to avoid BatchEncoding.to(device, dtype) shape bug.
            # pixel_values needs float cast; input_ids / attention_mask must stay as int.
            device = self._vlm.device
            vlm_dtype = torch.float16 if not self.load_in_8bit else torch.float32
            inputs = {}
            for k, v in raw_inputs.items():
                if k == "pixel_values":
                    inputs[k] = v.to(device, dtype=vlm_dtype)
                else:
                    inputs[k] = v.to(device)

            with torch.no_grad():
                generated = self._vlm.generate(**inputs, max_new_tokens=64)
            answer = self._vlm_processor.decode(
                generated[0], skip_special_tokens=True
            ).strip()
            # BLIP-2 often repeats the prompt prefix — strip it
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            return answer if answer else "unclear"
        except Exception as e:
            logger.warning(f"VLM inference failed: {e}")
            return "could not determine"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ground_and_answer(
        self, image: Image.Image, sub_questions: list[str]
    ) -> list[GroundedAnswer]:
        """
        For each sub-question: extract noun phrase → ground → crop → answer.

        Parameters
        ----------
        image : PIL.Image
            The full input image.
        sub_questions : list[str]
            Atomic sub-questions from the decomposer.

        Returns
        -------
        list[GroundedAnswer]
            One entry per sub-question with bbox (if found) and answer.
        """
        results: list[GroundedAnswer] = []
        for i, sq in enumerate(sub_questions):
            logger.info(f"  [{i+1}/{len(sub_questions)}] Grounding: {sq!r}")

            # 1. Extract noun phrase
            noun = extract_noun_phrase(sq, self.llm, self.llm_tokenizer)
            logger.debug(f"    Noun phrase: {noun!r}")

            # 2. Visual grounding
            grounding_result = self._run_gdino(image, noun)
            if grounding_result is not None and len(grounding_result) == 2:
                bbox, score = grounding_result
            else:
                bbox, score = None, 0.0

            # 3. Crop + VLM answer
            crop = bbox.crop(image, padding=self.crop_padding) if bbox else None
            answer = self._run_vlm(image, sq, crop=crop)

            results.append(
                GroundedAnswer(
                    sub_question=sq,
                    noun_phrase=noun,
                    sub_answer=answer,
                    bbox=bbox,
                    grounding_score=score,
                    grounding_success=(bbox is not None),
                    step_index=i,
                )
            )
        return results

    def unload(self):
        """Free GPU memory."""
        import gc, torch
        for attr in ("_vlm", "_gdino"):
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Mock for GPU-free testing
# ---------------------------------------------------------------------------

class MockGrounder(Grounder):
    """Returns canned results without loading any model."""

    def _load_vlm(self): pass
    def _load_gdino(self): pass

    def ground_and_answer(
        self, image: Image.Image, sub_questions: list[str]
    ) -> list[GroundedAnswer]:
        w, h = image.size
        results = []
        for i, sq in enumerate(sub_questions):
            # Fake staggered bounding boxes for visualization testing
            margin = 0.1 + i * 0.05
            bbox = BoundingBox(
                x1=int(w * margin),
                y1=int(h * margin),
                x2=int(w * (1 - margin)),
                y2=int(h * (1 - margin)),
            )
            results.append(
                GroundedAnswer(
                    sub_question=sq,
                    noun_phrase=f"[mock entity {i+1}]",
                    sub_answer=f"[mock answer to sub-question {i+1}]",
                    bbox=bbox,
                    grounding_score=0.85 - i * 0.1,
                    grounding_success=True,
                    step_index=i,
                )
            )
        return results
