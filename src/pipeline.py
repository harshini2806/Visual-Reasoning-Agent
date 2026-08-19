"""
pipeline.py — Visual Reasoning Agent Orchestrator

Wires together Decomposer → Grounder → Aggregator into a single clean interface.
Models are lazy-loaded on first use and the LLM is shared between Decomposer
and Aggregator to avoid loading it twice.

Usage:
    from src.pipeline import VisualReasoningPipeline
    from PIL import Image

    pipe = VisualReasoningPipeline()
    result = pipe.run(Image.open("photo.jpg"), "Is the person in red the driver?")

    print(result.final_answer)
    print(result.reasoning_chain)

Dry-run (no GPU):
    result = pipe.run(image, question, dry_run=True)
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image

from src.decomposer import Decomposer, MockDecomposer
from src.grounder import Grounder, MockGrounder, GroundedAnswer
from src.aggregator import Aggregator, MockAggregator, AggregatedResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline Result
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Complete output of one pipeline run."""
    question: str
    sub_questions: list[str]
    grounded_answers: list[GroundedAnswer]
    aggregated: AggregatedResult
    # Timing
    decompose_time_s: float = 0.0
    ground_time_s: float = 0.0
    aggregate_time_s: float = 0.0
    total_time_s: float = 0.0
    # Derived properties
    @property
    def final_answer(self) -> str:
        return self.aggregated.final_answer

    @property
    def reasoning_chain(self) -> str:
        return self.aggregated.reasoning_chain

    @property
    def confidence_note(self) -> str:
        return self.aggregated.confidence_note

    def timing_summary(self) -> str:
        return (
            f"Decompose: {self.decompose_time_s:.2f}s | "
            f"Ground: {self.ground_time_s:.2f}s | "
            f"Aggregate: {self.aggregate_time_s:.2f}s | "
            f"Total: {self.total_time_s:.2f}s"
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class VisualReasoningPipeline:
    """
    Multi-hop visual reasoning pipeline.

    Parameters
    ----------
    decomposer_model_id : str
        Model ID for the reasoning LLM (Qwen2.5-3B or Phi-3-mini).
    vlm_model_id : str
        Model ID for the VLM (BLIP-2 or LLaVA).
    gdino_model_id : str
        Model ID for Grounding DINO.
    load_in_4bit : bool
        4-bit quantization for LLM.
    load_in_8bit : bool
        8-bit quantization for VLM.
    max_sub_questions : int
        Cap on decomposed sub-questions per query.
    verbose : bool
        Enable INFO logging for pipeline stages.
    """

    def __init__(
        self,
        decomposer_model_id: str = Decomposer.DEFAULT_MODEL,
        vlm_model_id: str = Grounder.DEFAULT_VLM,
        gdino_model_id: str = Grounder.DEFAULT_GDINO,
        load_in_4bit: bool = True,
        load_in_8bit: bool = True,
        max_sub_questions: int = 5,
        verbose: bool = True,
    ):
        self.max_sub_questions = max_sub_questions

        if verbose:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
                datefmt="%H:%M:%S",
            )

        # Decomposer (also owns the LLM)
        self._decomposer = Decomposer(
            model_id=decomposer_model_id,
            load_in_4bit=load_in_4bit,
        )

        # Grounder (VLM + GDINO); reuses the LLM for noun extraction after load
        self._grounder = Grounder(
            vlm_model_id=vlm_model_id,
            gdino_model_id=gdino_model_id,
            load_in_8bit=load_in_8bit,
        )

        # Aggregator — will receive references to the already-loaded LLM
        self._aggregator = Aggregator(model_id=decomposer_model_id, load_in_4bit=load_in_4bit)

    def _share_llm_with_grounder(self):
        """
        After the decomposer's LLM is loaded, share it with the grounder
        so noun phrase extraction uses the same model without double-loading.
        """
        if (
            self._decomposer._model is not None
            and self._grounder.llm is None
        ):
            self._grounder.llm = self._decomposer._model
            self._grounder.llm_tokenizer = self._decomposer._tokenizer

    def _share_llm_with_aggregator(self):
        """After decomposer loads the LLM, share with aggregator."""
        if (
            self._decomposer._model is not None
            and self._aggregator._model is None
        ):
            self._aggregator._model = self._decomposer._model
            self._aggregator._tokenizer = self._decomposer._tokenizer

    # ------------------------------------------------------------------
    # Baseline (single VLM call, no decomposition)
    # ------------------------------------------------------------------

    def run_baseline(self, image: Image.Image, question: str) -> dict:
        """
        Baseline: single BLIP-2 call on the full image.
        Used for evaluation comparison.

        Returns
        -------
        dict with keys: answer, latency_s
        """
        self._grounder._load_vlm()
        start = time.perf_counter()
        answer = self._grounder._run_vlm(image, question)
        elapsed = time.perf_counter() - start
        return {"answer": answer, "latency_s": elapsed}

    # ------------------------------------------------------------------
    # Full Pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        image: Image.Image,
        question: str,
        dry_run: bool = False,
    ) -> PipelineResult:
        """
        Run the full multi-hop reasoning pipeline.

        Parameters
        ----------
        image : PIL.Image
            Input image.
        question : str
            Complex visual question.
        dry_run : bool
            If True, use mock models (no GPU needed). For testing only.

        Returns
        -------
        PipelineResult
        """
        if dry_run:
            return self._run_dry(image, question)

        total_start = time.perf_counter()

        # ── Stage 1: Decompose ──────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 1 — Decomposing: {question!r}")
        t0 = time.perf_counter()
        sub_questions = self._decomposer.decompose(question, self.max_sub_questions)
        decompose_time = time.perf_counter() - t0
        logger.info(f"[Pipeline] Got {len(sub_questions)} sub-questions in {decompose_time:.2f}s")
        for i, sq in enumerate(sub_questions, 1):
            logger.info(f"  [{i}] {sq}")

        # Share LLM handles now that decomposer has loaded
        self._share_llm_with_grounder()
        self._share_llm_with_aggregator()

        # ── Stage 2: Ground + Answer ────────────────────────────────────
        logger.info("[Pipeline] Stage 2 — Grounding & answering sub-questions")
        t0 = time.perf_counter()
        grounded_answers = self._grounder.ground_and_answer(image, sub_questions)
        ground_time = time.perf_counter() - t0
        logger.info(f"[Pipeline] Grounding complete in {ground_time:.2f}s")

        # ── Stage 3: Aggregate ──────────────────────────────────────────
        logger.info("[Pipeline] Stage 3 — Aggregating into final answer")
        t0 = time.perf_counter()
        aggregated = self._aggregator.aggregate(question, grounded_answers)
        aggregate_time = time.perf_counter() - t0
        logger.info(f"[Pipeline] Final answer: {aggregated.final_answer!r} ({aggregate_time:.2f}s)")

        total_time = time.perf_counter() - total_start

        return PipelineResult(
            question=question,
            sub_questions=sub_questions,
            grounded_answers=grounded_answers,
            aggregated=aggregated,
            decompose_time_s=decompose_time,
            ground_time_s=ground_time,
            aggregate_time_s=aggregate_time,
            total_time_s=total_time,
        )

    def _run_dry(self, image: Image.Image, question: str) -> PipelineResult:
        """Run with mock models for testing."""
        logger.info("[Pipeline] DRY RUN MODE — using mock models")
        mock_decomp = MockDecomposer()
        mock_grounder = MockGrounder()
        mock_agg = MockAggregator()

        sub_questions = mock_decomp.decompose(question)
        grounded_answers = mock_grounder.ground_and_answer(image, sub_questions)
        aggregated = mock_agg.aggregate(question, grounded_answers)

        return PipelineResult(
            question=question,
            sub_questions=sub_questions,
            grounded_answers=grounded_answers,
            aggregated=aggregated,
            decompose_time_s=0.01,
            ground_time_s=0.01,
            aggregate_time_s=0.01,
            total_time_s=0.03,
        )

    def unload_all(self):
        """Free all GPU memory."""
        self._decomposer.unload()
        self._grounder.unload()
        logger.info("[Pipeline] All models unloaded.")
