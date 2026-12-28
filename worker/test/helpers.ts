// Shared file: identical in all five RAG repos.
import { readFileSync } from "node:fs";
import { PGlite } from "@electric-sql/pglite";
import { vector } from "@electric-sql/pglite-pgvector";
import type { Env, Hit } from "../src/core/types";

// Only Cloudflare's runtime has this one. It passes bytes through unchanged.
(globalThis as any).IdentityTransformStream ??= TransformStream;

export const unit = (axis: number): number[] => Array.from({ length: 1024 }, (_, i) => (i === axis ? 1 : 0));

/** Workers AI: embeddings are unit vectors, and `model` plays the chat model. A string becomes a stream. */
export function fakeAi(model: (input: any, id: string) => unknown = () => modelStream("ok")) {
  const calls: { id: string; input: any }[] = [];
  const run = async (id: string, input: any) => {
    if ("text" in input) return { data: input.text.map((_: string, i: number) => unit(i)) };
    calls.push({ id, input });
    const out = await model(input, id);
    return typeof out === "string" ? new Response(out).body : out;
  };
  return { run, calls };
}

/** A Worker environment whose database, AI and rate limiter are stand-ins. */
export function fakeEnv(over: { AI?: unknown; ASK_LIMIT?: unknown } = {}): Env {
  return {
    AI: fakeAi(),
    ASSETS: {},
    ASK_LIMIT: { limit: async () => ({ success: true }) },
    SUPABASE_URL: "https://db.test",
    SUPABASE_KEY: "sb_publishable_test",
    ...over,
  } as unknown as Env;
}

export const hit = (id: string, over: Partial<Hit> = {}): Hit => ({
  id, content: `Title | Section\nBody of ${id}`, metadata: { title: `Title ${id}`, url: `https://example.org/${id}` }, score: 0.7, ...over,
});

export const ctx = () => {
  const waiting: Promise<unknown>[] = [];
  return { waitUntil: (p: Promise<unknown>) => void waiting.push(p), passThroughOnException() {}, props: {}, waiting } as
    unknown as ExecutionContext & { waiting: Promise<unknown>[] };
};

export const ask = (body: unknown, headers: Record<string, string> = {}) =>
  new Request("https://app.test/api/ask", { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body), headers });

/** The chat model's streaming format, as raw text. */
export const modelStream = (text: string, finish = "stop") => [
  { choices: [{ index: 0, delta: { role: "assistant", content: "", reasoning_content: null }, finish_reason: null }] },
  { choices: [{ index: 0, delta: { content: text }, finish_reason: null }] },
  { choices: [{ index: 0, delta: { reasoning_content: null }, finish_reason: finish }] },
  { choices: [], usage: {} },
  { response: "", usage: { prompt_tokens: 1, completion_tokens: 1 } },
].map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") + "data: [DONE]\n\n";

/** Reads a stream to its end and returns the JSON events in it. */
export async function events(resp: Response): Promise<any[]> {
  return (await resp.text()).split("\n").filter((l) => l.startsWith("data: {")).map((l) => JSON.parse(l.slice(6)));
}

/** Routes fetch calls to the given handlers by hostname. The daily count of questions always says "ok" and is not
 *  among the calls, unless there is a handler for "count". */
export function route(handlers: Record<string, (req: Request) => Response | Promise<Response>>) {
  const calls: Request[] = [];
  const stub = async (input: RequestInfo | URL, init?: RequestInit) => {
    const req = new Request(input as any, init as any) as unknown as Request;
    const count = req.url.endsWith("/rpc/rag_count_question");
    if (count && !handlers.count) return Response.json("ok");
    calls.push(req);
    const handler = count ? handlers.count : handlers[new URL(req.url).hostname];
    if (!handler) throw new Error(`unexpected request to ${req.url}`);
    return handler(req);
  };
  return Object.assign(stub, { calls });
}

/** An in-memory Postgres with this repo's schema applied. */
export async function database(): Promise<PGlite> {
  const db = await PGlite.create({ extensions: { vector } });
  await db.exec("create role anon nologin; create role authenticated nologin; create role service_role nologin;");
  await db.exec(readFileSync(new URL("../../db/schema.sql", import.meta.url), "utf8"));
  return db;
}

export async function insertChunk(db: PGlite, table: string, id: string, docId: string, content: string, metadata: object, embedding: number[]) {
  await db.query(
    `insert into rag.${table} (id, doc_id, content, metadata, content_hash, embedding) values ($1, $2, $3, $4, 'h', $5::extensions.halfvec)`,
    [id, docId, content, JSON.stringify(metadata), JSON.stringify(embedding)]);
}
