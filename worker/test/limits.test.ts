// Shared file: identical in all five RAG repos.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { PGlite } from "@electric-sql/pglite";
import { handle } from "../src/core/ask";
import { visitor } from "../src/core/limits";
import type { AppSpec } from "../src/core/types";
import { ask, ctx, database, fakeAi, fakeEnv, hit, route } from "./helpers";

const spec = {
  persona: "You are a test assistant.", filters: [], daily: { name: "test", visitor: 15, site: 80 },
  retrieve: async () => [hit("a")], card: () => ({}), facets: async () => ({}), stats: async () => ({ chunks: 1, documents: 1, updated_at: null }),
} as AppSpec;
const from = (ip: string) => ask({ question: "What?" }, { "cf-connecting-ip": ip });

afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

describe("who counts as one visitor", () => {
  it.each([
    ["1.2.3.4", "1.2.3.4"],
    ["2001:db8:1:2:3:4:5:6", "2001:db8:1:2::/64"],
    ["2001:0DB8:0001:0002:ffff::1", "2001:db8:1:2::/64"],
    ["2001:db8::1", "2001:db8:0:0::/64"],
    ["2001:db8:1::", "2001:db8:1:0::/64"],
  ])("%s is %s", (ip, key) => expect(visitor(from(ip))).toBe(key));
});

describe("the daily limits", () => {
  const answering = (result: string) => {
    const fetch = route({ count: () => Response.json(result) });
    vi.stubGlobal("fetch", fetch);
    return fetch;
  };

  it("counts the question without giving the database an address", async () => {
    const fetch = answering("ok");
    expect((await handle(spec, from("1.2.3.4"), fakeEnv(), ctx())).status).toBe(200);
    expect(fetch.calls[0]!.url).toBe("https://db.test/rest/v1/rpc/rag_count_question");
    const sent = (await fetch.calls[0]!.json()) as any;
    expect(sent).toEqual({ site: "test", visitor: expect.stringMatching(/^[0-9a-f]{32}$/), visitor_limit: 15, site_limit: 80 });
  });

  it("gives a visitor the same hash all day and another one the next day", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const hashes = [];
    for (const [time, ip] of [["2026-12-28T00:00:00Z", "1.2.3.4"], ["2026-12-28T23:59:59Z", "1.2.3.4"], ["2026-12-29T00:00:00Z", "1.2.3.4"], ["2026-12-28T00:00:00Z", "1.2.3.5"]] as const) {
      vi.setSystemTime(new Date(time));
      const fetch = answering("ok");
      await handle(spec, from(ip), fakeEnv(), ctx());
      hashes.push(((await fetch.calls[0]!.json()) as any).visitor);
    }
    expect(hashes[1]).toBe(hashes[0]);
    expect(new Set(hashes).size).toBe(3);
  });

  it.each([["visitor", "daily_limit"], ["site", "site_limit"]])("refuses when the limit of the %s is used up, before any AI call", async (result, code) => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(new Date("2026-12-31T06:00:00Z"));
    answering(result);
    const ai = fakeAi();
    const run = vi.spyOn(ai, "run");
    const resp = await handle(spec, from("1.2.3.4"), fakeEnv({ AI: ai }), ctx());
    expect(resp.status).toBe(429);
    expect(((await resp.json()) as any).error).toMatchObject({ code, retry_at: "2027-01-01T00:00:00.000Z" });
    expect(run).not.toHaveBeenCalled();
  });

  it("does not count a question that is not valid", async () => {
    const fetch = answering("ok");
    await handle(spec, ask({ question: "a" }), fakeEnv(), ctx());
    expect(fetch.calls).toHaveLength(0);
  });
});

describe("the count in the database", () => {
  let db: PGlite;
  beforeAll(async () => { db = await database(); });
  beforeEach(async () => { await db.exec("truncate rag.questions_asked"); });
  const count = async (site: string, who: string, perVisitor = 2, perSite = 3) =>
    (await db.query<any>("select public.rag_count_question($1, $2, $3, $4) r", [site, who, perVisitor, perSite])).rows[0].r;

  it("stops a visitor at their limit, and everyone at the site's limit", async () => {
    expect([await count("x", "a"), await count("x", "a"), await count("x", "a")]).toEqual(["ok", "ok", "visitor"]);
    expect([await count("x", "b"), await count("x", "c")]).toEqual(["ok", "site"]); // a refused question is not in the total
    expect(await count("y", "a")).toBe("ok");
  });

  it("starts again each day and forgets the days before", async () => {
    await db.exec("insert into rag.questions_asked values ('x', '2020-01-01', 'a', 2), ('x', '2020-01-01', '', 3)");
    expect(await count("x", "a")).toBe("ok");
    expect((await db.query("select * from rag.questions_asked where day = '2020-01-01'")).rows).toEqual([]);
  });

  it("can be used but not read or changed with the public key", async () => {
    await db.exec("set role anon");
    try {
      expect(await count("x", "a")).toBe("ok");
      await expect(db.query("select * from rag.questions_asked")).rejects.toThrow(/permission denied/);
      await expect(db.query("delete from rag.questions_asked")).rejects.toThrow(/permission denied/);
    } finally { await db.exec("reset role"); }
  });
});
