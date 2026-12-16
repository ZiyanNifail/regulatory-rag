"""Hybrid retrieval: dense vectors + Postgres full-text search, fused with Reciprocal Rank Fusion.

Regulatory questions mix concepts ("what changed for AI in hiring?") with exact identifiers
(docket numbers, CFR parts, agency acronyms). Dense search handles the first, keyword search the
second; RRF combines both rankings without having to calibrate their scores.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from .config import get_settings
from .embeddings import build_embedder
from .llm import build_llm
from .rag import RagEngine
from .store import Hit, build_store


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk.id] += 1.0 / (k + rank)
            by_id.setdefault(hit.chunk.id, hit)
    fused = sorted(scores, key=scores.get, reverse=True)
    return [Hit(by_id[cid].chunk, round(scores[cid], 5)) for cid in fused]


class RegulatoryEngine(RagEngine):
    card_fields = ("title", "url", "agency", "type", "published", "document_number")
    persona = (
        "You are RegRadar, a regulatory research assistant for compliance, legal and policy teams. "
        "Explain what each rule or proposal does, who it applies to, and key dates (comment deadlines, "
        "effective dates) exactly as the sources state them. Distinguish final rules from proposed rules. "
        "Close with: 'Verify against the official edition on govinfo.gov before relying on this.'"
    )
    max_chunks_per_document = 2

    def retrieve(self, question: str, filters: dict | None = None) -> list[Hit]:
        pool = self.top_k * 4
        dense = self.store.search(self.embedder.embed_query(question), pool, filters)
        keyword = self.store.keyword_search(question, pool, filters)
        hits, per_doc = [], defaultdict(int)
        for hit in reciprocal_rank_fusion([dense, keyword]):
            doc = hit.chunk.metadata.get("document_number", hit.chunk.id)
            if per_doc[doc] < self.max_chunks_per_document:  # keep the context diverse
                per_doc[doc] += 1
                hits.append(hit)
            if len(hits) == self.top_k:
                break
        return hits


@lru_cache
def get_engine() -> RegulatoryEngine:
    s = get_settings()
    return RegulatoryEngine(build_embedder(s), build_store(s, ("agency", "type", "year")), build_llm(s), s.top_k)
