import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import app, { spec } from "../src/index";
import { stamps } from "../public/files.js";
import { details, today } from "../public/site.js";
import { ask, ctx, events, fakeAi, fakeEnv, modelStream, route, unit } from "./helpers";

const PROPOSAL = {
  title: "Revisions to Occupational Radiation Protection Requirements", url: "https://www.federalregister.gov/d/2026-25906",
  type: "Proposed rule", action: "Notice of proposed rulemaking; request for comment.", agencies: ["Energy Department"],
  published: "2026-12-21", year: "2026", citation: "91 FR 83997", document_number: "2026-25906", comments_close_on: "2027-01-20", trimmed: true,
};
const RULE = {
  title: "Addressing Remote Access to Advanced Semiconductors", url: "https://www.federalregister.gov/d/2026-23529",
  type: "Rule", action: "Interim final rule.", agencies: ["Commerce Department", "Industry and Security Bureau"],
  published: "2026-11-19", year: "2026", citation: "91 FR 75000", document_number: "2026-23529",
  effective_on: "2026-11-19", comments_close_on: "2027-01-19", trimmed: false,
};
const row = (id: string, score: number, metadata: object = PROPOSAL, body = `Body of ${id}.`) =>
  ({ id, score, metadata, content: `Header | FR Doc. ${(metadata as any).document_number}\n${body}` });
const database = (rows: unknown[]) => route({
  "db.test": (req) => Response.json(req.url.endsWith("_search") ? rows : { chunks: 5, documents: 2, updated_at: null }),
});
const post = (question: string, env = fakeEnv(), filters = {}) => app.fetch(ask({ question, filters }) as any, env, ctx());

beforeEach(() => void vi.useFakeTimers({ now: new Date("2026-12-23T12:00:00Z"), toFake: ["Date"] }));
afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); });

describe("retrieval", () => {
  it("sends the question's vector, its words and the filters to the search function", async () => {
    const fetch = database([row("a", 0.7)]);
    vi.stubGlobal("fetch", fetch);
    await (await post("What is due?", fakeEnv(), { agency: "Energy Department", evil: "x" })).text();
    const body = (await fetch.calls[0]!.json()) as any;
    expect(fetch.calls[0]!.url).toContain("/rpc/federal_register_chunks_search");
    expect(body).toEqual({ query_embedding: `[${unit(0).join(",")}]`, query_text: "What is due?", match_count: 24, filter: { agency: "Energy Department" }, newest: false });
  });

  it("keeps the fused order and passes over far-off passages to fill eight places", async () => {
    vi.stubGlobal("fetch", database([row("far", 0.31), ...Array.from({ length: 12 }, (_, i) => row(`p${i}`, 0.5 + i / 100))]));
    const hits = await spec.retrieve(fakeEnv(), "What about semiconductors?", {});
    expect(hits.map((h) => h.id)).toEqual(["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"]);
  });

  const asked = async (question: string, filters = {}) => {
    const fetch = database([row("a", 0.7)]);
    vi.stubGlobal("fetch", fetch);
    await spec.retrieve(fakeEnv(), question, filters);
    const { query_text, filter, newest } = (await fetch.calls[0]!.json()) as any;
    return { words: query_text.match(/[a-z-]{3,}/gi)?.join(" ") ?? "", filter, newest };
  };

  it("asks for the newest documents on the subject, of the type named in the question", async () => {
    expect(await asked("Summarise the newest proposed rules on artificial intelligence and their comment deadlines."))
      .toEqual({ words: "the artificial intelligence and super intelligence", filter: { type: "Proposed rule" }, newest: true });
    expect(await asked("What are the most recent final rules on privacy?")).toMatchObject({ filter: { type: "Rule" }, newest: true });
    expect(await asked("latest proposed and final rules on privacy", { year: "2026" })).toMatchObject({ filter: { year: "2026" }, newest: true });
  });

  it("asks for the nearest comment deadlines from today in Washington on", async () => {
    vi.useFakeTimers({ now: new Date("2026-12-24T02:00:00Z"), toFake: ["Date"] });
    const sent = async (question: string) => {
      const fetch = database([row("a", 0.7)]);
      vi.stubGlobal("fetch", fetch);
      await spec.retrieve(fakeEnv(), question, {});
      return (await fetch.calls[0]!.json()) as any;
    };
    expect(await sent("Which rules close for comment soon?")).toMatchObject({ closing_from: "2026-12-23", newest: false, query_text: expect.stringMatching(/^Which\s+for\s+\?$/) });
    expect((await sent("What are the next comment deadlines on privacy?")).query_text).toContain("privacy");
    for (const other of ["When do comments close on the LNG rule?", "What happens next with drones?"]) expect(await sent(other)).not.toHaveProperty("closing_from");
  });

  it("also searches for the name that federal documents now use for artificial intelligence", async () => {
    expect((await asked("What do rules say about AI?")).words).toContain("super intelligence");
    expect((await asked("What do rules say about super intelligence and AI?")).words.match(/super/g)).toHaveLength(1);
    expect((await asked("What do rules say about aid?")).words).not.toContain("super");
  });

  it("leaves the visitor's own type filter and other questions alone", async () => {
    expect((await asked("Newest proposed rules on AI?", { type: "Rule" })).filter).toEqual({ type: "Rule" });
    const recent = "What do recent proposed rules say about banks?";
    expect(await asked(recent)).toMatchObject({ filter: {}, newest: false, words: expect.stringContaining("recent proposed rules") });
  });

  it.each(["What does FR Doc. 2026-25906 propose?", "2026-25906?", "Is (2026-25906) open for comment"])(
    "keeps a low-scoring passage that holds the document number asked for: %s", async (question) => {
      vi.stubGlobal("fetch", database([row("exact", 0.2), row("other", 0.2, RULE)]));
      expect((await spec.retrieve(fakeEnv(), question, {})).map((h) => h.id)).toEqual(["exact"]);
    });

  it("treats sections and control numbers as identifiers, but not years, dates or amounts", async () => {
    vi.stubGlobal("fetch", database([row("a", 0.2, RULE, "Under 31 CFR 1010.230 and ECCN 3A090, since 2026 and on 2026-12-21, $250,000 applies.")]));
    for (const q of ["What is 1010.230?", "Is eccn 3a090 covered?"]) expect(await spec.retrieve(fakeEnv(), q, {})).toHaveLength(1);
    for (const q of ["Who won in 2026?", "Weather on 2026-12-21?", "How do I win $250,000?"]) expect(await spec.retrieve(fakeEnv(), q, {})).toEqual([]);
  });

  it("says there is no match, without calling the model, when only stray words matched", async () => {
    vi.stubGlobal("fetch", database([row("a", 0.31), row("b", 0.28)]));
    const AI = fakeAi();
    expect(await events(await post("How do I fix a carburetor?", fakeEnv({ AI })))).toEqual([
      { type: "sources", sources: [] }, { type: "done", stop_reason: "no_match" }]);
    expect(AI.calls).toHaveLength(0);
  });
});

describe("what the model reads", () => {
  it("gives dates, agencies, type and citation with every passage", () => {
    expect(spec.context!(row("a", 0.7) as any)).toBe([
      "Type: Proposed rule (Notice of proposed rulemaking; request for comment.)",
      "Agencies: Energy Department",
      "Published: 2026-12-21, 91 FR 83997, FR Doc. 2026-25906",
      "Comments close: 2027-01-20 (still open)",
      "Only parts of this long document are in the index.",
      "Text: Body of a."].join("\n"));
    expect(spec.context!(row("b", 0.7, RULE) as any)).toBe([
      "Type: Rule (Interim final rule.)",
      "Agencies: Commerce Department, Industry and Security Bureau",
      "Published: 2026-11-19, 91 FR 75000, FR Doc. 2026-23529",
      "Comments close: 2027-01-19 (still open)",
      "In force from: 2026-11-19",
      "Text: Body of b."].join("\n"));
  });

  it("says when a deadline has passed, falls today, or is not on record", () => {
    const deadline = (over: object) => spec.context!(row("a", 0.7, { ...PROPOSAL, ...over }) as any).match(/Comments close: .*/)?.[0];
    expect(deadline({ comments_close_on: "2026-12-22" })).toBe("Comments close: 2026-12-22 (closed)");
    expect(deadline({ comments_close_on: "2026-12-23" })).toBe("Comments close: 2026-12-23 (still open)");
    expect(deadline({ comments_close_on: undefined })).toBe("Comments close: no date on record");
    expect(deadline({ type: "Rule", comments_close_on: undefined })).toBeUndefined();
  });

  it("adds the dates as printed, which say more than the record", () => {
    const text = spec.context!(row("a", 0.7, { ...RULE, dates: "Comply by July 19, 2027." }) as any);
    expect(text).toContain("Dates as printed: Comply by July 19, 2027.\nText:");
    const none = { ...PROPOSAL, comments_close_on: undefined, dates: "Comments are due by August 3, 2026." };
    expect(spec.context!(row("a", 0.7, none) as any)).not.toContain("no date on record");
  });

  it("goes by the date in Washington", () => {
    vi.setSystemTime(new Date("2027-01-21T03:00:00Z")); // still the evening of 20 January there
    expect(spec.context!(row("a", 0.7) as any)).toContain("2027-01-20 (still open)");
    vi.setSystemTime(new Date("2027-01-21T06:00:00Z"));
    expect(spec.context!(row("a", 0.7) as any)).toContain("2027-01-20 (closed)");
  });

  it("stays compact with eight full passages", async () => {
    const long = { ...PROPOSAL, title: "A title of the usual length for the register, about two printed lines, as here. ".repeat(2), agencies: ["Treasury Department", "Financial Crimes Enforcement Network"], dates: "DOE will accept comments, data, and information regarding the proposal received no later than January 20, 2027." };
    vi.stubGlobal("fetch", database(Array.from({ length: 24 }, (_, i) => row(`p${i}`, 0.6, long, "word ".repeat(260)))));
    const AI = fakeAi(() => modelStream("ok"));
    await (await post("What is due?", fakeEnv({ AI }))).text();
    expect(AI.calls[0]!.input.messages.at(-1).content.length / 4.2).toBeLessThan(3_700); // about 4.2 characters a token
  });
});

describe("the source card", () => {
  const show = { date: (d: string) => `<${d}>`, count: String };
  const card = (document: object) => spec.card(row("a", 0.7, document) as any) as any;
  const stamped = (document: object) => stamps(card(document), today()).map((s) => `${s.text} <${s.day}>`);

  it("shows type, agencies and publication, and stamps the effective date and comment deadline", () => {
    vi.setSystemTime(new Date("2026-12-24T12:00:00Z"));
    expect(details(card(RULE), show)).toEqual(["Rule", "Commerce Department", "Industry and Security Bureau", "published <2026-11-19>", undefined]);
    expect(stamped(RULE)).toEqual(["Comment by <2027-01-19>", "In force since <2026-11-19>"]);
  });

  it("mentions dates it does not list, and goes by the date in Washington", () => {
    vi.setSystemTime(new Date("2027-01-21T03:00:00Z"));
    expect(details(card({ ...PROPOSAL, other_dates: true }), show).at(-1)).toBe("more dates in the document");
    expect(stamped(PROPOSAL)).toEqual(["Comment by <2027-01-20>"]);
  });

  it("says that a past deadline has closed and leaves out dates that are not known", () => {
    expect(stamped({ ...PROPOSAL, comments_close_on: "2026-12-22" })).toEqual(["Comments closed <2026-12-22>"]);
    expect(stamped({ ...PROPOSAL, comments_close_on: undefined })).toEqual([]);
    expect(details(card(PROPOSAL), show).filter(Boolean)).toEqual(["Proposed rule", "Energy Department", "published <2026-12-21>"]);
  });
});
