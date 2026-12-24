"""Federal Register ingestion. The records and the text in fixtures/ are real, from the public API."""
import json
import os
from datetime import date
from functools import partial
from pathlib import Path

import httpx
import pytest

from app import ingest
from app.embeddings import HashEmbedder
from app.pipeline import Document
from app.sources import KEEP_DAYS, MAX_CHUNKS, TOPICS, _mentions, chunk_document, list_documents, tidy
from app.store import MemoryStore
from tests.test_kit import pg  # noqa: F401  (the Postgres fixture)

FIXTURES = Path(__file__).parent / "fixtures"
RECORDS = {r["document_number"]: r for r in json.loads((FIXTURES / "documents.json").read_text(encoding="utf-8"))}
WITHDRAWAL, CHIPS, SEC, ENERGY = "2026-22809", "2026-23529", "2026-25395", "2026-25906"
FULL_TEXT = (FIXTURES / "2026-22809.txt").read_text(encoding="utf-8")
TODAY = date(2026, 12, 23)
BUSY = httpx.Response(429, text="High endpoint volume; temporarily deactivated.")


def full_text(text):
    """A full text page. The real ones start with a head that ends in the document's number."""
    head = "" if "[FR Doc No:" in text else "[Federal Register Volume 91, Number 243]\n[FR Doc No: 2026-25906]\n\n"
    return httpx.Response(200, text=f"<html><body><pre>\n{head}{text}\n</pre></body></html>")


class Register:
    """Stands in for federalregister.gov. `texts` maps a document number to a body, a response, or a list
    of responses to give in turn (the last one repeats)."""

    def __init__(self, records, texts=None):
        self.records, self.texts = list(records), texts or {}
        self.searches, self.read = [], []

    def __call__(self, request):
        if request.url.path == "/api/v1/documents.json":
            params = request.url.params
            self.searches.append(params)
            since = params["conditions[publication_date][gte]"]
            found = [r for r in self.records if r["publication_date"] >= since
                     and params["conditions[term]"] in r.get("found_by", [params["conditions[term]"]])]
            found.sort(key=lambda r: r["publication_date"], reverse=True)
            # A search without matches has no "results" key at all.
            page = found[:int(params["per_page"])]
            return httpx.Response(200, json={"count": len(found)} | ({"results": page} if page else {}))
        number = request.url.path.rsplit("/", 1)[1].removesuffix(".txt")
        self.read.append(number)
        reply = self.texts.get(number, f"Text of {number} about artificial intelligence.")
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        return reply if isinstance(reply, httpx.Response) else full_text(reply)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


class RegisterMemory(MemoryStore):
    def published(self):
        return {doc_id: chunk.metadata["published"] for doc_id, chunk, _ in self.rows.values()}

    def vectors(self, texts):
        return {chunk.text: vector for _, chunk, vector in self.rows.values() if chunk.text in texts}


def record(number, published="2026-12-21", **over):
    url = f"https://www.federalregister.gov/documents/full_text/text/{published.replace('-', '/')}/{number}.txt"
    return RECORDS[ENERGY] | {"document_number": number, "publication_date": published, "raw_text_url": url} | over


def update(register, store=None, **kwargs):
    store = RegisterMemory() if store is None else store
    args = {"topics": ["artificial intelligence"], "today": TODAY, "sleep": lambda s: None} | kwargs
    return store, ingest.update_index(store, HashEmbedder(32), register.client(), **args)


def chunks_of(store, number):
    return [chunk for doc_id, chunk, _ in store.rows.values() if doc_id == number]


def document(text, topics=("artificial intelligence",), **over):
    register = Register([RECORDS[ENERGY] | over], {ENERGY: text})
    listed = list_documents(topics, date(2026, 8, 25), register.client(), lambda s: None)
    return next(ingest.fetch_documents(listed, register.client(), [], lambda s: None))


# --- searching -------------------------------------------------------------------------------
def test_search_asks_for_dates_and_all_agencies_of_rules_and_proposals():
    register = Register(RECORDS.values())
    list_documents(["artificial intelligence"], date(2026, 8, 25), register.client(), lambda s: None)
    params = register.searches[0]
    assert params.get_list("conditions[type][]") == ["RULE", "PRORULE"]
    assert {"comments_close_on", "effective_on", "agencies", "citation"} <= set(params.get_list("fields[]"))


def test_a_document_found_by_two_topics_is_listed_once_with_both():
    register = Register([record("2026-1", found_by=["a", "b"]), record("2026-2", found_by=["b"])])
    listed = list_documents(["a", "b", "nothing"], date(2026, 8, 25), register.client(), lambda s: None)
    assert {d["document_number"]: d["topics"] for d in listed} == {"2026-1": ["a", "b"], "2026-2": ["b"]}


def test_a_topic_with_more_matches_than_the_limit_is_reported(caplog, monkeypatch):
    monkeypatch.setattr("app.sources.MAX_PER_TOPIC", 2)
    register = Register([record(f"2026-{i}") for i in range(5)])
    listed = list_documents(["artificial intelligence"], date(2026, 8, 25), register.client(), lambda s: None)
    assert len(listed) == 2 and "5 documents" in caplog.text


def test_a_search_that_fails_stops_the_run_instead_of_indexing_less():
    def down(request):
        return httpx.Response(503)
    with pytest.raises(httpx.HTTPStatusError):
        list_documents(["a"], TODAY, httpx.Client(transport=httpx.MockTransport(down)), lambda s: None)


# --- what is stored --------------------------------------------------------------------------
def test_no_stored_string_contains_a_nul_byte():
    dirty = {"title": "Radiation\0 Protection", "abstract": "The\0 Department", "action": "Proposed\0 rule.",
             "citation": "91 FR\0 83997", "agencies": [{"name": "Energy\0 Department"}]}
    running_head = "\0\0Federal Register / Vol. 91, No. 180 / Friday, September 18, 2026 / \nProposed Rules\0\0"
    store, _ = update(Register([RECORDS[ENERGY] | dirty], {ENERGY: f"One.\n\n{running_head}\n\nTwo\0 words."}))
    chunk, = chunks_of(store, ENERGY)
    assert "\0" not in chunk.text and "\\u0000" not in json.dumps(chunk.metadata)
    assert chunk.metadata["title"] == "Radiation Protection" and chunk.metadata["agencies"] == ["Energy Department"]


def test_a_real_document_is_indexed_whole():
    store, _ = update(Register([RECORDS[WITHDRAWAL]], {WITHDRAWAL: FULL_TEXT}), topics=["anti-money laundering"])
    chunks = chunks_of(store, WITHDRAWAL)
    text = "\n".join(c.text for c in chunks)
    assert "hereby\nwithdrawn" in text and "Secretary of the Board" in text
    assert all(c.metadata["trimmed"] is False for c in chunks) and len(chunks) <= 12
    first_line = chunks[3].text.split("\n")[0]
    assert first_line.startswith("Threshold for the Requirement To Collect")
    assert "Proposed rule, Treasury Department, Financial Crimes Enforcement Network" in first_line
    assert "November 9, 2026" in first_line and "FR Doc. 2026-22809" in first_line and "91 FR 70824" in first_line
    assert {"title", "url"} <= chunks[0].metadata.keys()


def test_page_breaks_and_print_marks_do_not_cut_sentences():
    text = tidy(FULL_TEXT)
    assert "Legal Division, Board of\nGovernors of the Federal Reserve System" in text
    assert "[[Page" not in text and "-----" not in text and "www.gpo.gov" not in text
    assert '"Agencies"' in text and "``" not in text
    assert "in amounts of \n$3,000 or more. The Recordkeeping Rule" in text


def test_units_keep_their_exponents():
    assert "15 [mu]g/m\\3\\ limit" in tidy("a 15 [mu]g/m\\3\\ limit.\\12\\ Next")


def test_text_between_stray_nul_bytes_is_kept():
    assert "effective January 1" in tidy("The rule is\0 effective January 1\0 and later.")


def test_all_agencies_are_stored_without_nameless_sub_offices():
    agencies = [{"name": "Homeland Security Department"}, {"raw_name": "Office of the Secretary"},
                {"name": "Coast Guard"}]
    assert document("x", agencies=agencies).metadata["agencies"] == ["Homeland Security Department", "Coast Guard"]
    assert document("x", agencies=[{"raw_name": "Office of the Secretary"}]).metadata["agencies"] == ["Office of the Secretary"]


def test_comment_deadline_and_effective_date_are_stored():
    chips = document("x", **RECORDS[CHIPS]).metadata
    assert (chips["type"], chips["comments_close_on"], chips["effective_on"]) == ("Rule", "2027-01-19", "2026-11-19")
    assert chips["year"] == "2026" and chips["action"] == "Interim final rule."


def test_a_proposal_never_gets_an_effective_date():
    # The register's record says effective_on 2026-12-14 for this proposal, which is only its publication date.
    assert RECORDS[SEC]["effective_on"] == "2026-12-14"
    sec = document("x", **RECORDS[SEC]).metadata
    assert sec["type"] == "Proposed rule" and sec["comments_close_on"] == "2027-02-12" and "effective_on" not in sec


def dated(printed, kind="Rule", **over):
    text = f"AGENCY: A.\n\nDATES: {printed}\n\nFOR FURTHER INFORMATION CONTACT: Someone, by January 5, 2030.\n"
    return document(text, **({"type": kind, "publication_date": "2026-11-09", "effective_on": None, "comments_close_on": None} | over)).metadata


def test_the_printed_dates_are_kept_because_the_record_leaves_some_out():
    # As printed in 2026-19493, whose record has neither the comment deadline nor the end of the moratorium.
    m = dated("\n    Effective date: This IFC is effective on September 22, 2026.\n    Comment date: To be assured consideration, "
              "comments must be \nreceived at one of the addresses provided below, by November 21, 2026.")
    assert m["dates"].startswith("Effective date: This IFC") and m["dates"].endswith("below, by November 21, 2026.")
    assert "Someone" not in m["dates"] and m["other_dates"] is True


def test_dates_come_from_the_record_when_the_text_has_no_such_section():
    assert document("No section here.").metadata["dates"].startswith("DOE will accept comments")


def test_long_dates_are_cut_and_only_unknown_dates_are_flagged():
    assert len(dated("The rule applies in many steps. " * 100)["dates"]) <= 500
    assert "other_dates" not in dated("Effective January 1, 2027.", effective_on="2027-01-01")


def test_an_effective_date_long_before_publication_is_a_misprint():
    # 2026-22750 was published in November 2026 and its record says 4 January 2026.
    assert "effective_on" not in dated("Effective January 4, 2026.", effective_on="2026-01-04")
    assert dated("Effective November 5, 2026.", effective_on="2026-11-05")["effective_on"] == "2026-11-05"


def test_protected_email_addresses_are_decoded_and_scripts_dropped():
    # Both as served by the site in 2026-23429 and 2026-22743.
    text = ('by email at <a href="/cdn-cgi/l/email-protection#84cbc7d6d4f6edf2e5e7fdc4ececf7aae3ebf2"><span class="__cf_email__" '
            'data-cfemail="5d121e0f0d2f342b3c3e241d35352e733a322b">[email&#160;protected]</span></a>.\n'
            '</pre><script data-cfasync="false" src="/cdn-cgi/email-decode.min.js"></script>')
    chunk, = chunk_document(document(text))
    assert chunk.text.endswith("by email at OCRPrivacy@hhs.gov.")


# --- long documents --------------------------------------------------------------------------
FILLER = "Hospitals submit claims under the fee schedule described in this part, as amended. " * 16


def test_the_new_federal_name_counts_as_artificial_intelligence():
    assert _mentions("artificial intelligence", "Super \nIntelligence, SI and AI, not SIP or si") == 3
    assert "super intelligence" in TOPICS


def long_text(total, mentions):
    """Each paragraph fills one chunk. Those listed in `mentions` talk about the topic."""
    return "\n\n".join(f"Paragraph {i}. " + ("Uses of artificial \nintelligence. " if i in mentions else "") + FILLER[:1250]
                       for i in range(total))


def test_a_long_document_keeps_its_start_and_every_mention_of_its_topics():
    chunks = chunk_document(document(long_text(200, {150, 199})))
    kept = [c.id for c in chunks]
    assert kept[:12] == [f"{ENERGY}:{i}" for i in range(12)]
    assert [c.text for c in chunks[12:] if "artificial" in c.text] == [c.text for c in chunks[12:]] and len(chunks) == 14
    assert "Paragraph 199." in chunks[-1].text  # far past the old 60,000 character cut
    assert all(c.metadata["trimmed"] is True for c in chunks)


def test_a_long_document_is_capped_and_keeps_the_strongest_mentions():
    doc = document(long_text(300, set(range(300))) + "\n\nArtificial intelligence, AI, AI and AI again.")
    chunks = chunk_document(doc)
    assert len(chunks) == MAX_CHUNKS and "AI, AI and AI again" in chunks[-1].text
    order = [int(c.id.split(":")[1]) for c in chunks]
    assert order == sorted(order)


def test_topics_outside_the_built_in_list_need_all_their_words():
    text = "\n\n".join([FILLER[:1250]] * 12 + ["Quantum physics. " + FILLER[:1200], "Quantum key computing. " + FILLER[:1200]])
    chunks = chunk_document(document(text, topics=["quantum computing"]))
    assert len(chunks) == 13 and "Quantum key computing" in chunks[-1].text


# --- failures --------------------------------------------------------------------------------
def test_a_busy_server_is_retried_until_the_full_text_arrives():
    register = Register([record("2026-1")], {"2026-1": [BUSY] * 6 + [full_text("The full text.")]})
    store, stats = update(register)
    assert stats["failed"] == [] and "The full text." in chunks_of(store, "2026-1")[0].text


def test_a_document_whose_text_cannot_be_fetched_fails_and_the_others_finish():
    register = Register([record("2026-1"), record("2026-2"), record("2026-3")], {"2026-2": BUSY})
    store, stats = update(register)
    assert stats["failed"] == ["2026-2"]
    assert store.document_ids() == {"2026-1", "2026-3"}  # nothing is indexed from the abstract alone


@pytest.mark.parametrize("page", [full_text(""), httpx.Response(200, text="<html><h1>Request Access</h1><p>Automated "
                                                                          "access to this site is limited.</p></html>")])
def test_a_page_that_is_not_the_document_is_a_failure(page):
    store, stats = update(Register([record("2026-1"), record("2026-2")], {"2026-2": page}))
    assert stats["failed"] == ["2026-2"] and store.document_ids() == {"2026-1"}


@pytest.mark.parametrize("over, texts", [({"raw_text_url": None}, {}), ({}, {"2026-1": httpx.Response(404)})])
def test_a_document_without_full_text_is_indexed_from_its_abstract(over, texts):
    store, stats = update(Register([record("2026-1", **over)], texts))
    chunk, = chunks_of(store, "2026-1")
    assert stats["failed"] == [] and "The Department of Energy" in chunk.text and "January 20, 2027" in chunk.text


def test_the_run_gives_up_when_the_server_stays_down():
    register = Register([record(f"2026-{i}", f"2026-12-{i}") for i in range(10, 20)], {f"2026-{i}": BUSY for i in range(10, 18)})
    store, stats = update(register)
    assert store.document_ids() == {"2026-19", "2026-18"}
    assert sorted(stats["failed"]) == [f"2026-{i}" for i in range(10, 18)]
    assert set(register.read) == {"2026-19", "2026-18", "2026-17", "2026-16", "2026-15"}


def test_scattered_failures_do_not_end_the_run():
    register = Register([record(f"2026-{i}") for i in range(10, 20)], {f"2026-{i}": BUSY for i in (11, 13, 15, 17, 18)})
    store, stats = update(register)
    assert len(stats["failed"]) == 5 and len(store.document_ids()) == 5


def test_the_command_exits_with_an_error_that_names_what_failed(monkeypatch):
    class Settings:
        database_url = ""

    class Store(RegisterMemory):
        def __init__(self, *args): super().__init__()
        def __enter__(self): return self
        def __exit__(self, *exc): pass
    register = Register([record("2026-1"), record("2026-2")], {"2026-2": BUSY})
    monkeypatch.setattr(ingest, "get_settings", Settings)
    monkeypatch.setattr(ingest, "build_embedder", lambda s: HashEmbedder(32))
    monkeypatch.setattr(ingest, "RegisterStore", Store)
    monkeypatch.setattr(ingest, "new_client", register.client)
    monkeypatch.setattr(ingest, "update_index", partial(ingest.update_index, today=TODAY, sleep=lambda s: None))
    with pytest.raises(SystemExit) as stopped:
        ingest.main([])
    assert "2026-2" in str(stopped.value) and "2026-1," not in str(stopped.value)


# --- the daily run ---------------------------------------------------------------------------
def test_a_daily_run_reads_new_documents_and_the_last_week_only():
    register = Register([record("2026-1", "2026-09-10"), record("2026-2", "2026-12-14"), record("2026-3", "2026-12-21")])
    store, stats = update(register)
    assert stats["documents"] == 3
    register.records.append(record("2026-4", "2026-12-22"))
    register.read.clear()
    _, stats = update(register, store)
    assert sorted(register.read) == ["2026-2", "2026-3", "2026-4"] and stats["embedded"] == 1


def test_a_document_that_failed_long_ago_is_still_picked_up():
    register = Register([record("2026-1", "2026-09-10"), record("2026-2")], {"2026-1": BUSY})
    store, stats = update(register)
    assert stats["failed"] == ["2026-1"]
    register.texts.clear()
    _, stats = update(register, store)
    assert stats["failed"] == [] and store.document_ids() == {"2026-1", "2026-2"}


def test_after_a_long_outage_nothing_in_between_is_missed():
    register = Register([record("2026-1", "2026-11-02")])
    store, _ = update(register, today=date(2026, 11, 3))
    register.records += [record("2026-2", "2026-11-20"), record("2026-3", "2026-12-22")]
    update(register, store)
    assert store.document_ids() == {"2026-1", "2026-2", "2026-3"}


def test_a_run_for_one_topic_leaves_what_other_topics_kept():
    text = "\n\n".join([FILLER[:1250]] * 15 + ["Artificial intelligence. " + FILLER[:1200], "Quantum computing. " + FILLER[:1200]])
    register = Register([record("2026-1", "2026-09-10", found_by=["artificial intelligence", "quantum computing"]),
                         record("2026-2", "2026-12-21", found_by=["artificial intelligence"])], {"2026-1": text})
    store, _ = update(register)
    register.read.clear()
    update(register, store, topics=["quantum computing"], days=KEEP_DAYS)
    kept = "\n".join(c.text for c in chunks_of(store, "2026-1"))
    assert register.read == ["2026-1"] and "Artificial intelligence." in kept and "Quantum computing." in kept


def test_asking_for_days_reads_them_all_again():
    register = Register([record("2026-1", "2026-09-10"), record("2026-2", "2026-12-01"), record("2026-3")])
    store, _ = update(register)
    register.read.clear()
    update(register, store, days=30)
    assert sorted(register.read) == ["2026-2", "2026-3"] and len(store.document_ids()) == 3


def test_an_unchanged_run_embeds_nothing():
    register = Register(RECORDS.values(), {WITHDRAWAL: FULL_TEXT})
    store, first = update(register)
    _, second = update(register, store, days=KEEP_DAYS)
    assert first["embedded"] > 4 and second["documents"] == 4 and second["embedded"] == 0


def test_a_change_to_the_record_reuses_the_vectors_of_unchanged_passages():
    class Counting(HashEmbedder):
        texts = []

        def embed(self, texts):
            self.texts += texts
            return super().embed(texts)
    text = "\n\n".join(f"Part {i}. " + FILLER[:1200] for i in range(3))
    register = Register([record("2026-1")], {"2026-1": text})
    store, _ = update(register)
    before = {doc_id: vector for doc_id, (_, _, vector) in store.rows.items()}
    register.records[0]["comments_close_on"] = "2027-03-01"
    register.texts["2026-1"] = text.replace("Part 2.", "Part two.")
    ingest.update_index(store, embedder := Counting(32), register.client(), topics=["a"], today=TODAY, sleep=lambda s: None)
    assert len(embedder.texts) == 1 and "Part two." in embedder.texts[0]
    assert {c.metadata["comments_close_on"] for c in chunks_of(store, "2026-1")} == {"2027-03-01"}
    assert store.rows["2026-1:0"][2] == before["2026-1:0"]


def test_old_documents_age_out_and_a_partial_run_removes_nothing_else():
    register = Register([record("2026-1", "2026-08-25"), record("2026-2", "2026-12-01"), record("2026-3")])
    store, _ = update(register)
    assert "2026-1" in store.document_ids()  # published exactly KEEP_DAYS before TODAY
    _, stats = update(register, store, topics=["another topic"], days=5, today=date(2026, 12, 24))
    assert store.document_ids() == {"2026-2", "2026-3"} and stats["aged_out"] == 1


def test_a_run_with_nothing_new_succeeds():
    register = Register([record("2026-1", "2026-12-01", found_by=["a"]), record("2026-2", "2026-12-21", found_by=["b"])])
    store, _ = update(register, topics=["a", "b"])
    _, stats = update(register, store, topics=["a"])
    assert stats["documents"] == 0 and len(store.document_ids()) == 2


def test_a_search_without_any_match_is_an_error():
    with pytest.raises(RuntimeError, match="no documents"):
        update(Register([]))


@pytest.mark.parametrize("days", ["0", str(KEEP_DAYS + 1), "x"])
def test_days_outside_the_kept_period_are_refused(days):
    with pytest.raises(SystemExit):
        ingest.main(["--days", days])


# --- Postgres --------------------------------------------------------------------------------
@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set")
def test_a_real_document_reaches_postgres(pg):  # noqa: F811
    url, table = pg
    head = "\0\0Federal Register / Vol. 91, No. 215 / Monday, November 9, 2026 / \nProposed Rules\0\0"
    register = Register([RECORDS[WITHDRAWAL] | {"title": "Funds\0 transfers"}, record("2026-1", "2026-09-10")],
                        {WITHDRAWAL: FULL_TEXT.replace("I. Background", f"{head}\n\nI. Back\0ground")})
    with ingest.RegisterStore(url, table) as store:
        args = {"topics": ["anti-money laundering"], "today": TODAY, "sleep": lambda s: None}
        first = ingest.update_index(store, HashEmbedder(1024), register.client(), **args)
        again = ingest.update_index(store, HashEmbedder(1024), register.client(), **args)
        assert store.published() == {WITHDRAWAL: "2026-11-09", "2026-1": "2026-09-10"}
        text = register.texts[WITHDRAWAL].replace("Bank Secrecy", "Bank  Secrecy")
        changed = Register([RECORDS[WITHDRAWAL] | {"title": "Funds transfers", "comments_close_on": "2027-01-01"}], {WITHDRAWAL: text})

        class Refusing(HashEmbedder):
            def embed(self, texts):
                raise AssertionError("every passage already has a vector")
        ingest.update_index(store, Refusing(1024), changed.client(), **args)
        kept, = store._run(lambda cur: cur.execute(
            f"select count(*) from {store.table} where metadata->>'comments_close_on' = '2027-01-01'").fetchone())
        assert kept == first["chunks"] - 1
        later = ingest.update_index(store, HashEmbedder(1024), register.client(), **args | {"today": date(2027, 1, 20)})
    assert first["embedded"] == first["chunks"] > 5 and again["embedded"] == 0
    assert later["aged_out"] == 1
