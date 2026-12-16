import json

import httpx
from fastapi.testclient import TestClient

from app.embeddings import HashEmbedder
from app.engine import RegulatoryEngine, reciprocal_rank_fusion
from app.llm import EchoLLM
from app.pipeline import run_ingest
from app.sources import chunk_document, fetch_documents
from app.store import Chunk, Hit, MemoryStore

DOCS = [
    {"document_number": "2026-01234", "title": "Cyber Incident Reporting for Critical Infrastructure",
     "type": "Rule", "action": "Final rule.", "publication_date": "2026-10-02", "effective_on": "2027-01-01",
     "agencies": [{"name": "Cybersecurity and Infrastructure Security Agency", "slug": "cisa"}],
     "abstract": "This final rule requires covered entities to report substantial cyber incidents within 72 hours.",
     "html_url": "https://www.federalregister.gov/documents/2026/10/02/2026-01234/x",
     "raw_text_url": "https://www.federalregister.gov/documents/full_text/text/2026/10/02/2026-01234.txt"},
    {"document_number": "2026-05678", "title": "Use of Automated Decision Tools in Lending",
     "type": "Proposed Rule", "action": "Proposed rule; request for comment.", "publication_date": "2026-11-15",
     "agencies": [{"name": "Consumer Financial Protection Bureau", "slug": "cfpb"}],
     "abstract": "The Bureau proposes adverse action notice requirements when artificial intelligence models are used.",
     "html_url": "https://www.federalregister.gov/documents/2026/11/15/2026-05678/y", "raw_text_url": None},
]
FULL_TEXT = ("SUMMARY: CISA issues this rule. Covered entities must report a covered cyber incident within 72 "
             "hours and ransom payments within 24 hours. DATES: Effective January 1, 2027.")


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("documents.json"):
        term = request.url.params["conditions[term]"]
        assert request.url.params.get_list("conditions[type][]") == ["RULE", "PRORULE"]
        results = [d for d in DOCS if term.split()[0] in (d["title"] + d["abstract"]).lower()]
        return httpx.Response(200, json={"count": len(results), "results": results, "next_page_url": None})
    if request.url.path.endswith(".txt"):
        return httpx.Response(200, text=FULL_TEXT)
    return httpx.Response(404)


def client() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_and_dedupe_across_topics():
    docs = list(fetch_documents(["cyber incident", "cyber reporting", "artificial intelligence"],
                                client=client(), pause=0))
    assert [d.id for d in docs] == ["2026-01234", "2026-05678"]
    assert "72 hours" in docs[0].text and docs[0].metadata["agency"].startswith("Cybersecurity")
    assert docs[1].text.startswith("The Bureau proposes")  # falls back to abstract without full text


def test_chunks_have_header_and_year():
    doc = next(fetch_documents(["cyber"], client=client(), pause=0))
    chunks = chunk_document(doc)
    assert chunks[0].text.startswith("Cyber Incident Reporting")
    assert "FR Doc. 2026-01234" in chunks[0].text
    assert chunks[0].metadata["year"] == "2026"


def test_rrf_prefers_items_ranked_by_both():
    a, b, c = (Hit(Chunk(i, i, {}), 0) for i in "abc")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c]])
    assert fused[0].chunk.id == "b"


def build_engine():
    store = MemoryStore()
    run_ingest(fetch_documents(["cyber", "artificial"], client=client(), pause=0), chunk_document,
               HashEmbedder(256), store)
    return RegulatoryEngine(HashEmbedder(256), store, EchoLLM(), top_k=3)


def test_hybrid_finds_exact_document_number_and_filters():
    eng = build_engine()
    hits = eng.retrieve("What does FR Doc 2026-05678 propose?")
    assert hits[0].chunk.metadata["document_number"] == "2026-05678"
    only_rules = eng.retrieve("reporting deadlines", {"type": "Rule"})
    assert {h.chunk.metadata["type"] for h in only_rules} == {"Rule"}


def test_api(monkeypatch):
    eng = build_engine()
    from app import main

    monkeypatch.setattr(main, "get_engine", lambda: eng)
    api = TestClient(main.app)
    res = api.post("/api/ask", json={"question": "cyber incident reporting deadline", "filters": {"bogus": "x"}})
    assert res.status_code == 200 and res.json()["sources"]
    assert api.get("/api/options/year").json() == ["2026"]
    with api.stream("POST", "/api/ask/stream", json={"question": "AI lending notices"}) as resp:
        events = [json.loads(l[6:]) for l in resp.iter_lines() if l.startswith("data: ")]
    assert events[-1] == {"type": "done"}
