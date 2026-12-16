"""HTTP entrypoint: `uvicorn app.main:app`."""
from .engine import get_engine
from .sources import TYPES
from .web import create_app

BRANDING = {
    "title": "RegRadar",
    "tagline": "Hybrid-search RAG over recent US Federal Register rules and proposals, with citations to every document.",
    "accent": "#1d4ed8",
    "examples": [
        "What recent rules affect how companies report cybersecurity incidents?",
        "Summarise the newest proposed rules on artificial intelligence and their comment deadlines.",
        "Which agencies proposed changes to anti-money laundering requirements, and what do they require?",
        "What do recent export control rules say about advanced semiconductors?",
    ],
    "filters": [{"key": "agency", "label": "Agency", "options": "/api/options/agency"},
                {"key": "type", "label": "Type", "options": "/api/options/type"},
                {"key": "year", "label": "Year", "options": "/api/options/year"}],
    "meta_fields": ["type", "agency", "published"],
    "stream": True,
    "footer": "Data: <a href='https://www.federalregister.gov/reader-aids/developer-resources/rest-api'>"
              "FederalRegister.gov API</a> (US government works). Not the official legal edition; "
              "not affiliated with NARA or the Office of the Federal Register.",
}

app = create_app(lambda: get_engine(), BRANDING, allowed_filters=("agency", "type", "year"))


@app.get("/api/options/agency")
def agency_options() -> list[str]:
    return get_engine().store.distinct("agency")


@app.get("/api/options/type")
def type_options() -> list[str]:
    return list(TYPES.values())


@app.get("/api/options/year")
def year_options() -> list[str]:
    return sorted(get_engine().store.distinct("year"), reverse=True)
