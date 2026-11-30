"""Sentence-level NLI Faithfulness & Citation Precision verifier (CUDA DeBERTa-v3)."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

import torch

from vellum.generation.llm import split_legal_sentences
from vellum.retrieval.dense import resolve_device
from vellum.schemas import ClaimVerdict, RetrievalHit, VerificationReport

CITATION_BLOCK_RE = re.compile(r"\[([^\[\]]+)\]")
CITATION_NORM_RE = re.compile(r"[^a-z0-9]+")
REG_ART_RE = re.compile(
    r"(eu\s*ai\s*act|ai\s*act|gdpr|nis\s*2)\s*(?:art(?:icle)?\.?)\s*(\d+[a-z]?)",
    re.IGNORECASE,
)


@runtime_checkable
class NLIScorer(Protocol):
    """Protocol for Natural Language Inference premise-hypothesis scorers."""

    def score_pairs(
        self, pairs: list[tuple[str, str]]
    ) -> list[tuple[float, float, float]]:
        """Return list of (entailment, neutral, contradiction) probabilities for each (premise, hypothesis)."""
        ...


class DebertaNLIScorer:
    """Lazy-loading CUDA FP16 NLI scorer backed by DeBERTa-v3-base-mnli-fever-anli (~360 MB FP16)."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "auto",
        use_fp16: bool = True,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.use_fp16 = bool(use_fp16 and self.device.startswith("cuda"))
        self.batch_size = batch_size
        self.max_length = max_length
        self._tokenizer = None
        self._model = None
        self._label_indices: tuple[int, int, int] = (0, 1, 2)  # (entail, neutral, contra)

    def _load(self):
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            dtype=dtype,
        )
        model.to(self.device)
        model.eval()

        # Dynamically map id2label so any MNLI checkpoint works reliably
        entail_idx, neutral_idx, contra_idx = 0, 1, 2
        for idx, label in model.config.id2label.items():
            low = str(label).lower()
            if "entail" in low:
                entail_idx = int(idx)
            elif "neutral" in low:
                neutral_idx = int(idx)
            elif "contra" in low:
                contra_idx = int(idx)

        self._label_indices = (entail_idx, neutral_idx, contra_idx)
        self._tokenizer = tokenizer
        self._model = model
        return tokenizer, model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def score_pairs(
        self, pairs: list[tuple[str, str]]
    ) -> list[tuple[float, float, float]]:
        if not pairs:
            return []
        tokenizer, model = self._load()
        ent_i, neu_i, con_i = self._label_indices
        results: list[tuple[float, float, float]] = []

        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                premises = [p for p, _ in batch]
                hypotheses = [h for _, h in batch]
                inputs = tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = model(**inputs).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                for row in probs:
                    results.append((float(row[ent_i]), float(row[neu_i]), float(row[con_i])))

        return results

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._tokenizer = None
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()


def extract_citations(text: str) -> list[str]:
    """Extract individual inline legal citations from bracketed blocks like '[GDPR Art. 33 §1]'."""
    found: list[str] = []
    for block in CITATION_BLOCK_RE.findall(text):
        for part in re.split(r"\s*;\s*", block.strip()):
            item = part.strip()
            if item and REG_ART_RE.search(item):
                found.append(item)
    return found


def strip_citations(sentence: str) -> str:
    """Remove inline '[...]' citation tags to yield a clean hypothesis sentence for NLI."""
    cleaned = CITATION_BLOCK_RE.sub("", sentence)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _norm_key(label: str) -> str:
    return CITATION_NORM_RE.sub("", label.lower())


def _reg_art_key(label: str) -> tuple[str, str] | None:
    m = REG_ART_RE.search(label)
    if not m:
        return None
    reg = re.sub(r"\s+", "", m.group(1).lower())
    if reg in ("aiact", "euaiact"):
        reg = "ai_act"
    elif reg == "nis2":
        reg = "nis2"
    elif reg == "gdpr":
        reg = "gdpr"
    return (reg, m.group(2).lower())


def match_citation_to_hits(citation: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Match an emitted citation string back to its retrieved legal clause(s)."""
    c_norm = _norm_key(citation)
    exact = [h for h in hits if _norm_key(h.chunk.citation_label) == c_norm]
    if exact:
        return exact

    # Fallback: match same regulation + article_num if LLM omitted the §paragraph suffix
    key = _reg_art_key(citation)
    if key is not None:
        reg_code, art_num = key
        by_art = [
            h
            for h in hits
            if h.chunk.regulation_code == reg_code and h.chunk.article_num.lower() == art_num
        ]
        if by_art:
            return by_art
    return []


class FaithfulnessVerifier:
    """Verifies every sentence of a generated answer against its cited EU regulatory clauses."""

    def __init__(
        self,
        scorer: NLIScorer | None = None,
        min_entailment: float = 0.50,
        max_contradiction: float = 0.45,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "auto",
        use_fp16: bool = True,
    ) -> None:
        self.scorer: NLIScorer = scorer or DebertaNLIScorer(
            model_name=model_name,
            device=device,
            use_fp16=use_fp16,
        )
        self.min_entailment = min_entailment
        self.max_contradiction = max_contradiction

    def verify(self, answer: str, hits: list[RetrievalHit]) -> VerificationReport:
        sentences = split_legal_sentences(answer)
        if not sentences:
            return VerificationReport(
                faithfulness_score=0.0,
                citation_precision=0.0,
                supported_claims=0,
                total_claims=0,
                invalid_citations=[],
                claim_verdicts=[],
            )

        verdicts: list[ClaimVerdict] = []
        invalid_citations: list[str] = []
        total_emitted_citations = 0
        supported_citations = 0

        # Prepare batched NLI pairs for efficiency on GPU
        pending_jobs: list[tuple[int, str, list[str], list[RetrievalHit]]] = []
        nli_pairs: list[tuple[str, str]] = []
        job_pair_slices: list[tuple[int, int]] = []

        for idx, sentence in enumerate(sentences):
            cites = extract_citations(sentence)
            hypothesis = strip_citations(sentence)
            if not cites:
                verdicts.append(
                    ClaimVerdict(
                        sentence=sentence,
                        citations=[],
                        matched_doc_ids=[],
                        verdict="uncited",
                    )
                )
                continue

            total_emitted_citations += len(cites)
            matched_hits: list[RetrievalHit] = []
            seen_ids: set[str] = set()
            for cite in cites:
                matches = match_citation_to_hits(cite, hits)
                if not matches:
                    invalid_citations.append(cite)
                for m in matches:
                    if m.chunk.doc_id not in seen_ids:
                        seen_ids.add(m.chunk.doc_id)
                        matched_hits.append(m)

            if not matched_hits:
                verdicts.append(
                    ClaimVerdict(
                        sentence=sentence,
                        citations=cites,
                        matched_doc_ids=[],
                        verdict="unsupported",
                    )
                )
                continue

            start_i = len(nli_pairs)
            for mh in matched_hits:
                premise = f"{mh.chunk.citation_label} ({mh.chunk.article_title}): {mh.chunk.text}"
                nli_pairs.append((premise, hypothesis))
            end_i = len(nli_pairs)

            pending_jobs.append((idx, sentence, cites, matched_hits))
            job_pair_slices.append((start_i, end_i))
            # Placeholder to preserve original sentence order
            verdicts.append(ClaimVerdict(sentence=sentence, citations=cites))

        nli_outputs = self.scorer.score_pairs(nli_pairs) if nli_pairs else []

        for (verdict_idx, sentence, cites, matched_hits), (s_i, e_i) in zip(
            pending_jobs, job_pair_slices, strict=True
        ):
            slice_scores = nli_outputs[s_i:e_i]
            # Pick strongest entailing cited clause
            best_ent, best_neu, best_con = max(slice_scores, key=lambda t: t[0])
            max_con = max(t[2] for t in slice_scores)

            if best_ent >= self.min_entailment and best_con < self.max_contradiction:
                verdict_label = "supported"
                # Count how many valid citations in this sentence supported the claim
                for cite in cites:
                    if match_citation_to_hits(cite, hits):
                        supported_citations += 1
            elif max_con >= 0.50:
                verdict_label = "contradicted"
            else:
                verdict_label = "unsupported"

            verdicts[verdict_idx] = ClaimVerdict(
                sentence=sentence,
                citations=cites,
                matched_doc_ids=[m.chunk.doc_id for m in matched_hits],
                entailment_score=round(best_ent, 4),
                neutral_score=round(best_neu, 4),
                contradiction_score=round(best_con, 4),
                verdict=verdict_label,
            )

        total_claims = len(verdicts)
        supported_claims = sum(1 for v in verdicts if v.verdict == "supported")
        faithfulness = supported_claims / total_claims if total_claims else 0.0
        citation_precision = (
            supported_citations / total_emitted_citations if total_emitted_citations else 0.0
        )

        return VerificationReport(
            faithfulness_score=round(faithfulness, 4),
            citation_precision=round(citation_precision, 4),
            supported_claims=supported_claims,
            total_claims=total_claims,
            invalid_citations=list(dict.fromkeys(invalid_citations)),
            claim_verdicts=verdicts,
        )
