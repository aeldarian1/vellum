"""Model-agnostic LLM clients (OpenAI-compatible / Ollama + deterministic grounded extractive fallback)."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

import httpx

from vellum.config import LLMConfig
from vellum.retrieval.bm25 import legal_tokenize
from vellum.schemas import RetrievalHit

ABSTENTION_MESSAGE = "Insufficient evidence in the regulatory corpus."

# Sentence boundary regex that avoids splitting legal abbreviations (Art., Reg., Dir., No., §1.)
_ABBREV_PROTECT = re.compile(
    r"\b(Art|Arts|No|Nos|Reg|Dir|Para|Sec|Ch|cf|e\.g|i\.e|etc|vs|U\.S|E\.U)\.",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9‘“'\"(])")
_LEADING_NUM_RE = re.compile(r"^\s*(?:\d+\.|(?:\([a-z0-9]+\)))\s+", re.IGNORECASE)


def split_legal_sentences(text: str) -> list[str]:
    """Split legal English text into clean sentences without breaking on 'Art. 33' or 'No. 1'."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    sentinel = "<DOT>"
    protected = _ABBREV_PROTECT.sub(lambda m: f"{m.group(1)}{sentinel}", cleaned)
    # Also protect decimal numbers like 2.5 or 3.1
    protected = re.sub(r"(\d)\.(\d)", rf"\1{sentinel}\2", protected)
    # Protect leading paragraph markers like "1. In the case..."
    protected = re.sub(r"^(\d+)\.\s+", rf"\1{sentinel} ", protected)

    parts = [p.replace(sentinel, ".").strip() for p in _SENT_SPLIT_RE.split(protected)]
    return [p for p in parts if p]


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for any text-generation backend plugged into Vellum."""

    @property
    def provider_name(self) -> str: ...

    def generate(
        self,
        *,
        query: str,
        hits: list[RetrievalHit],
        system_prompt: str,
        user_prompt: str,
    ) -> str: ...


class ExtractiveGroundedLLM:
    """Deterministic zero-key synthesizer that composes strictly cited answers from retrieved clauses.

    Every emitted sentence is extracted directly from top-scoring legal clauses and tagged with
    its canonical inline citation (e.g. ``[GDPR Art. 33 §1]``), ensuring high faithfulness and
    zero external API dependency.
    """

    def __init__(self, max_sentences: int = 3, max_clauses: int = 3) -> None:
        self.max_sentences = max_sentences
        self.max_clauses = max_clauses

    @property
    def provider_name(self) -> str:
        return "extractive"

    def generate(
        self,
        *,
        query: str,
        hits: list[RetrievalHit],
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if not hits:
            return ABSTENTION_MESSAGE

        query_tokens = set(legal_tokenize(query))
        top_score = max(hits[0].scores.final_score, 1e-6)

        # Keep top clauses that remain meaningfully relevant relative to top-1
        selected_hits: list[RetrievalHit] = [hits[0]]
        for h in hits[1 : self.max_clauses]:
            ratio = h.scores.final_score / top_score
            if h.scores.rerank_score is not None:
                if h.scores.rerank_score >= 0.35 and ratio >= 0.45:
                    selected_hits.append(h)
            elif ratio >= 0.65:
                selected_hits.append(h)

        candidates: list[tuple[float, int, str, str]] = []
        seen_norm: set[str] = set()

        for hit_idx, hit in enumerate(selected_hits):
            citation = hit.chunk.citation_label
            sentences = split_legal_sentences(hit.chunk.text)
            if not sentences:
                continue

            base_weight = 1.0 / (1.0 + 0.35 * hit_idx)
            if hit.scores.rerank_score is not None:
                base_weight *= 0.5 + 0.5 * hit.scores.rerank_score

            for s_idx, raw_sent in enumerate(sentences):
                sent = _LEADING_NUM_RE.sub("", raw_sent).strip()
                if len(sent) < 25:
                    continue
                if len(sent) > 420:
                    # Keep concise statutory clause without mid-word truncation
                    cut = sent[:400].rsplit(";", 1)[0]
                    if len(cut) < 120:
                        cut = sent[:400].rsplit(",", 1)[0]
                    sent = cut.rstrip(" ,;:") + "."

                if sent[-1] not in ".!?":
                    sent = sent.rstrip(" ;:,") + "."
                # Capitalize cleanly after stripping leading paragraph number
                if sent and sent[0].islower():
                    sent = sent[0].upper() + sent[1:]

                norm_key = re.sub(r"\W+", "", sent.lower())[:80]
                if norm_key in seen_norm:
                    continue
                seen_norm.add(norm_key)

                s_tokens = set(legal_tokenize(sent))
                overlap = len(query_tokens & s_tokens) / max(len(query_tokens), 1)
                position_bonus = 0.20 if s_idx == 0 else 0.0
                score = base_weight + 0.65 * overlap + position_bonus
                candidates.append((score, hit_idx, sent, citation))

        if not candidates:
            fallback_sent = _LEADING_NUM_RE.sub("", hits[0].chunk.text).strip()
            if len(fallback_sent) > 400:
                fallback_sent = fallback_sent[:395].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
            return f"{fallback_sent} [{hits[0].chunk.citation_label}]"

        # Pick top-1 from primary hit first, then highest-scoring remaining sentences
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen: list[tuple[int, str, str]] = []
        used_citations: dict[str, int] = {}

        for _score, hit_idx, sent, citation in candidates:
            if used_citations.get(citation, 0) >= 2:
                continue
            chosen.append((hit_idx, sent, citation))
            used_citations[citation] = used_citations.get(citation, 0) + 1
            if len(chosen) >= self.max_sentences:
                break

        # Order by hit rank for coherent legal reading
        chosen.sort(key=lambda item: item[0])
        formatted_lines: list[str] = []
        for _hit_idx, sent, citation in chosen:
            body = sent.rstrip(".")
            formatted_lines.append(f"{body} [{citation}].")

        return " ".join(formatted_lines)


class OpenAICompatibleLLM:
    """Zero-SDK HTTP client for Ollama (/v1) or any OpenAI-compatible chat completions API."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @property
    def provider_name(self) -> str:
        return f"{self.config.provider}:{self.config.model}"

    def generate(
        self,
        *,
        query: str,
        hits: list[RetrievalHit],
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            response = client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()


def build_llm_client(config: LLMConfig) -> LLMClient:
    """Instantiate the configured LLM backend with automatic extractive fallback."""
    provider = config.provider.lower().strip()
    if provider in ("ollama", "openai", "openai_compatible"):
        return OpenAICompatibleLLM(config)
    return ExtractiveGroundedLLM()
