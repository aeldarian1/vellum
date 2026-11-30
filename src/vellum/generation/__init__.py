"""Grounded generation, inline citation extraction, abstention gating, and NLI faithfulness verification."""

from vellum.generation.generator import VellumEngine, build_user_prompt
from vellum.generation.llm import (
    ABSTENTION_MESSAGE,
    ExtractiveGroundedLLM,
    LLMClient,
    OpenAICompatibleLLM,
    build_llm_client,
    split_legal_sentences,
)
from vellum.generation.verifier import (
    DebertaNLIScorer,
    FaithfulnessVerifier,
    NLIScorer,
    extract_citations,
    strip_citations,
)

__all__ = [
    "ABSTENTION_MESSAGE",
    "DebertaNLIScorer",
    "ExtractiveGroundedLLM",
    "FaithfulnessVerifier",
    "LLMClient",
    "NLIScorer",
    "OpenAICompatibleLLM",
    "VellumEngine",
    "build_llm_client",
    "build_user_prompt",
    "extract_citations",
    "split_legal_sentences",
    "strip_citations",
]
