import { readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import type { PGlite } from "@electric-sql/pglite";
import { database, insertChunk, unit } from "./helpers";

const T = "federal_register_chunks";
const TREASURY = ["Treasury Department", "Financial Crimes Enforcement Network"];
const EXAMPLES = [
  ["What recent rules affect how companies report cybersecurity incidents?", "cyber"],
  ["Summarise the newest proposed rules on artificial intelligence and their comment deadlines.", "ai"],
  ["Which agencies proposed changes to anti-money laundering requirements, and what do they require?", "aml"],
  ["What do recent export control rules say about advanced semiconductors?", "chips"],
] as const;
const PASSAGES: Record<string, [text: string, metadata: object]> = {
  cyber: ["A covered entity must report a covered cybersecurity incident to CISA within 72 hours.",
    { agencies: ["Homeland Security Department", "Cybersecurity and Infrastructure Security Agency"], type: "Rule", year: "2026" }],
  ai: ["The Bureau seeks comment on models that use artificial intelligence to make lending decisions.",
    { agencies: ["Consumer Financial Protection Bureau"], type: "Proposed rule", year: "2026" }],
  aml: ["FinCEN proposes that investment advisers keep an anti-money laundering program under the Bank Secrecy Act.",
    { agencies: TREASURY, type: "Proposed rule", year: "2025" }],
  chips: ["A license is required to export advanced semiconductors to an overseas data center.",
    { agencies: ["Commerce Department", "Industry and Security Bureau"], type: "Rule", year: "2026" }],
};
const header = (id: string) => `Notice ${id} | Rule, published December 21, 2026, FR Doc. 2026-${id}`;

/** 120 passages of ordinary regulatory text, on axes far from any question, plus the four above. */
async function filled(): Promise<PGlite> {
  const db = await database();
  for (let i = 0; i < 120; i++) {
    await insertChunk(db, T, `f${i}`, `filler${i}`,
      `${header(String(10000 + i))}\nThis recent rule describes what agencies propose and require. Comments on the proposed rules are due.`,
      { agencies: ["Agriculture Department"], type: "Rule", year: "2026" }, unit(100 + i));
  }
  let axis = 300;
  for (const [id, [text, metadata]] of Object.entries(PASSAGES)) {
    await insertChunk(db, T, id, `doc-${id}`, `${header(id)}\n${text}`, metadata, unit(axis++));
  }
  return db;
}

let db: PGlite;
beforeAll(async () => { db = await filled(); });
const search = async (vector: number[], text: string, count = 10, filter: object = {}, on = db) =>
  (await on.query<any>(`select * from ${T}_search($1, $2, $3, $4)`, [JSON.stringify(vector), text, count, JSON.stringify(filter)])).rows;
/** Points at 30 filler passages, so that the ranking by meaning holds nothing else. */
const fillers = unit(-1).map((_, axis) => (axis >= 100 && axis < 130 ? 0.18 : 0));
const ids = (rows: any[]) => rows.map((r) => r.id);
const mix = (...parts: [number, number][]) => { const v = unit(-1); for (const [axis, x] of parts) v[axis] = x; return v; };

describe("keyword search", () => {
  it.each(EXAMPLES)("finds the right passage for %j even when the vector points elsewhere", async (question, id) => {
    const rows = await search(unit(1), question, 5);
    expect(ids(rows)).toContain(id);
    expect(rows.find((r) => r.id === id).score).toBeCloseTo(0, 3); // the score stays the cosine similarity
  });

  it("is not led by words that are all over the register", async () => {
    // Only fillers contain "recent rules ... require", so matching those words must not count.
    const rows = await search(unit(1), EXAMPLES[3][0], 1);
    expect(ids(rows)).toEqual(["chips"]);
  });

  it("prefers a passage with more of the question's words to one that repeats a single word", async () => {
    const own = await filled();
    await insertChunk(own, T, "repeats", "repeats", `${header("repeats")}\n${"The fund held money for the state. ".repeat(20)}`,
      { agencies: TREASURY, type: "Rule", year: "2026" }, unit(700));
    const rows = await search(fillers, "Which agencies changed anti-money laundering programs?", 48, {}, own);
    expect(ids(rows)).toContain("repeats");
    expect(ids(rows).indexOf("aml")).toBeLessThan(ids(rows).indexOf("repeats"));
  });

  it("finds a document by its number", async () => {
    expect(ids(await search(unit(1), "What does FR Doc. 2026-10042 propose?", 2))).toContain("f42");
  });

  it.each(["What is it?", "'; drop table x; --", "a & b | !c <-> (d", "\\' \\\\ ''", "https://a.gov/it's?x='1'&y=\\2", "%_*:*", "??!", ""])(
    "copes with %j", async (text) => {
      expect(await search(unit(100), text, 3)).toHaveLength(3);
    });
});

describe("fused ranking", () => {
  it("puts a passage found both ways above one found one way", async () => {
    // The vector alone prefers f7, then "chips".
    const rows = await search(mix([107, 0.8], [303, 0.6]), "advanced semiconductors");
    expect(ids(rows).slice(0, 2)).toEqual(["chips", "f7"]);
    expect(rows[0].score).toBeCloseTo(0.6, 2);
    expect(rows[1].score).toBeCloseTo(0.8, 2);
  });

  it("works on meaning alone when no word is shared", async () => {
    expect(ids(await search(unit(302), "zzz", 1))).toEqual(["aml"]);
  });

  it("returns at most three passages of one document, and the others still get in", async () => {
    const own = await filled();
    for (let i = 0; i < 40; i++) {
      await insertChunk(own, T, `long${i}`, "long", `${header("long")}\nPart ${i} on advanced semiconductors and export licenses.`,
        { agencies: ["Commerce Department"], type: "Rule", year: "2026" }, mix([303, 0.9], [400 + i, 0.43]));
    }
    const rows = await search(unit(303), "advanced semiconductors export", 10, {}, own);
    expect(rows).toHaveLength(10);
    expect(ids(rows).filter((id) => id.startsWith("long"))).toHaveLength(3);
    expect(ids(rows)).toContain("chips");
  });

  it("counts a document's passages across both rankings", async () => {
    const own = await filled();
    const metadata = { agencies: TREASURY, type: "Rule", year: "2026" };
    for (let i = 0; i < 4; i++) {
      await insertChunk(own, T, `near${i}`, "split", `${header("split")}\nPart ${i}.`, metadata, mix([800, 0.9], [810 + i, 0.43]));
      await insertChunk(own, T, `word${i}`, "split", `${header("split")}\nStablecoin reserves, part ${i}.`, metadata, unit(820 + i));
    }
    const rows = await search(unit(800), "stablecoin reserves", 48, {}, own);
    expect(ids(rows).filter((id) => /near|word/.test(id))).toHaveLength(3);
  });

  it("caps the number of rows", async () => {
    expect((await search(unit(1), "rule", 10_000)).length).toBeLessThanOrEqual(48);
  });
});

describe("speed", () => {
  it("reads the question's vector once, not once for every passage", async () => {
    // Postgres 17 always plans a function's body without knowing its arguments. Newer versions do so after a few calls.
    const source = readFileSync(new URL("../../db/schema.sql", import.meta.url), "utf8");
    const body = source.match(/chunks_search\([\s\S]*?as \$\$([\s\S]*?)\$\$;/)![1]!
      .replace(/\bquery_embedding\b/g, "$1").replace(/\bquery_text\b/g, "$2").replace(/\bmatch_count\b/g, "$3").replace(/\bfilter\b/g, "$4").replace(/\bnewest\b/g, "$5").replace(/\bclosing_from\b/g, "$6");
    await db.exec("set search_path = rag, extensions, public; set plan_cache_mode = force_generic_plan");
    try {
      await db.exec(`prepare search(text, text, int, jsonb, boolean, date) as ${body}`);
      const plan = await db.query<any>(`explain (verbose) execute search('${JSON.stringify(unit(1))}', 'cybersecurity', 5, '{}', false, null)`);
      const distances = plan.rows.map((r) => r["QUERY PLAN"]).filter((line) => line.includes("<=>"));
      expect(distances.length).toBeGreaterThan(0);
      for (const line of distances) expect(line).not.toContain("$1");
    } finally {
      await db.exec("reset search_path; reset plan_cache_mode; deallocate all");
    }
  });
});

describe("the newest documents", () => {
  let own: PGlite;
  const newest = async (text: string, filter: object = {}, count = 24) => (await own.query<any>(
    `select * from ${T}_search($1, $2, $3, $4, true)`, [JSON.stringify(unit(900)), text, count, JSON.stringify(filter)])).rows;

  beforeAll(async () => {
    own = await database();
    const add = (id: string, doc: string, published: string, body: string, vector: number[], type = "Proposed rule") =>
      insertChunk(own, T, id, doc, `${header(doc)}\n${body}`, { agencies: ["A"], type, year: "2026", published }, vector);
    // Off the subject and newer than everything else.
    for (let i = 0; i < 200; i++) await add(`x${i}`, `x${i}`, "2026-12-22", "Grazing on public land.", unit(i));
    // On the subject: the older a document, the closer it is.
    for (let i = 0; i < 14; i++) {
      for (const part of [0, 1]) {
        const close = 0.9 - i * 0.03;
        await add(`s${i}.${part}`, `s${i}`, `2026-${String(9 + Math.floor(i / 5)).padStart(2, "0")}-${10 + i}`,
          "Uses of artificial intelligence.", mix([900, close - part * 0.01], [300 + 2 * i + part, Math.sqrt(1 - close ** 2)]), i === 11 ? "Rule" : "Proposed rule");
      }
    }
  });

  it("are the most relevant ones, ordered by date, with one passage each", async () => {
    expect(ids(await newest("artificial intelligence"))).toEqual(Array.from({ length: 12 }, (_, i) => `s${11 - i}.0`));
  });

  it("are still found when fewer rows are asked for, and follow the filter", async () => {
    expect(ids(await newest("artificial intelligence", { type: "Proposed rule" }, 3))).toEqual(["s12.0", "s10.0", "s9.0"]);
  });

  it("are the newest of all when the question names no subject", async () => {
    expect((await newest("the")).every((r) => r.metadata.published === "2026-12-22")).toBe(true);
  });
});

describe("the next comment deadlines", () => {
  let own: PGlite;
  const closing = async (text: string, filter: object = {}, count = 24) => (await own.query<any>(
    `select * from ${T}_search($1, $2, $3, $4, false, '2026-12-23')`, [JSON.stringify(unit(900)), text, count, JSON.stringify(filter)])).rows;

  beforeAll(async () => {
    own = await database();
    const deadlines = { past: "2026-12-22", today: "2026-12-23", later: "2027-02-01", soon: "2026-12-28", none: undefined };
    let axis = 0;
    for (const [id, comments_close_on] of Object.entries(deadlines)) {
      for (const part of [0, 1]) {
        await insertChunk(own, T, `${id}.${part}`, id, `${header(id)}\n${id === "later" ? "Grazing on public land." : "Pipelines."}`,
          { agencies: ["A"], type: "Proposed rule", year: "2026", published: "2026-12-01", comments_close_on }, unit(axis++));
      }
    }
  });

  it("list each open document once, nearest deadline first, however far it is from the question", async () => {
    const rows = await closing("which for");
    expect(rows.map((r) => r.id.split(".")[0])).toEqual(["today", "soon", "later"]);
    expect(rows.every((r) => r.score === 1)).toBe(true);
  });

  it("follow the filter", async () => {
    expect(await closing("which for", { type: "Rule" })).toEqual([]);
  });
});

describe("filters", () => {
  it.each(TREASURY)("match any agency of a document: %s", async (agency) => {
    expect(ids(await search(unit(300), "cybersecurity incident", 10, { agency }))).toEqual(["aml"]);
  });

  it("combine, and leave nothing when nothing fits", async () => {
    expect(ids(await search(unit(300), "report", 10, { type: "Proposed rule", year: "2026" }))).toEqual(["ai"]);
    expect(await search(unit(300), "report", 10, { agency: "Treasury Department", year: "2026" })).toEqual([]);
    expect(await search(unit(300), "report", 10, { agency: "Treasury" })).toEqual([]);
  });

  it("find a rare match however far it is from the question", async () => {
    expect(ids(await search(unit(1), "zzz", 10, { agency: "Industry and Security Bureau" }))).toEqual(["chips"]);
  });
});

describe("facets and stats", () => {
  it("offer every agency and only the types and years that exist, newest year first", async () => {
    const { f } = (await db.query<any>(`select ${T}_facets() f`)).rows[0];
    expect(f).toEqual({
      agency: ["Agriculture Department", "Commerce Department", "Consumer Financial Protection Bureau",
        "Cybersecurity and Infrastructure Security Agency", "Financial Crimes Enforcement Network",
        "Homeland Security Department", "Industry and Security Bureau", "Treasury Department"],
      type: ["Proposed rule", "Rule"],
      year: ["2026", "2025"],
    });
    for (const [key, values] of Object.entries<string[]>(f)) {
      for (const value of values) expect(await search(unit(1), "rule", 1, { [key]: value })).toHaveLength(1);
    }
    expect((await db.query<any>(`select ${T}_stats() s`)).rows[0].s).toMatchObject({ chunks: 124, documents: 124 });
  });

  it("work on an empty table", async () => {
    const empty = await database();
    expect((await empty.query<any>(`select ${T}_facets() f`)).rows[0].f).toEqual({ agency: [], type: [], year: [] });
    expect((await empty.query<any>(`select ${T}_stats() s`)).rows[0].s).toEqual({ chunks: 0, documents: 0, updated_at: null });
    expect(await search(unit(1), "rule", 5, {}, empty)).toEqual([]);
  });
});

it("replaces the older search functions, so that a call is never ambiguous", async () => {
  for (const more of ["", ", newest boolean"]) {
    await db.exec(`create function public.${T}_search(query_embedding text, query_text text, match_count int, filter jsonb${more}) returns int language sql as 'select 1'`);
  }
  await db.exec(readFileSync(new URL("../../db/schema.sql", import.meta.url), "utf8"));
  expect((await db.query<any>(`select count(*)::int n from pg_proc where proname = '${T}_search'`)).rows[0].n).toBe(1);
});

describe("the public key", () => {
  const as = async (role: string, sql: string) => {
    await db.exec(`set role ${role}`);
    try { return await db.query<any>(sql); } finally { await db.exec("reset role"); }
  };

  it("can run the read functions and nothing else", async () => {
    expect((await as("anon", `select ${T}_stats() s`)).rows[0].s.chunks).toBe(124);
    expect((await as("anon", `select id from ${T}_search('${JSON.stringify(unit(300))}', 'cybersecurity', 1)`)).rows).toEqual([{ id: "cyber" }]);
    await expect(as("anon", `select * from rag.${T}`)).rejects.toThrow(/permission denied/);
    await expect(as("anon", `delete from rag.${T}`)).rejects.toThrow(/permission denied/);
  });

  it("is separate from the ingestion role, which can write but not run the functions", async () => {
    await as("rag_ingest", `update rag.${T} set content = content || ' Changed.' where id = 'f1'`);
    expect((await db.query<any>(`select content from rag.${T} where id = 'f1'`)).rows[0].content).toContain("Changed.");
    await expect(as("rag_ingest", `select ${T}_stats()`)).rejects.toThrow(/permission denied/);
  });
});
