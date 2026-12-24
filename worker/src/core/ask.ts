// Shared file: identical in all five RAG repos.
import { notReady } from "./db";
import { AppError, errorResponse, eventStream, SSE_HEADERS, sseBytes } from "./http";
import { streamAnswer } from "./llm";
import { systemPrompt, userMessage } from "./prompt";
import type { AppSpec, Env, Filters, Hit } from "./types";

const MAX_BODY = 8_000;

/** Handles every /api/ request. The pages themselves are static files, served without this code. */
export async function handle(spec: AppSpec, request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  try {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/meta" && request.method === "GET") {
      const [stats, facets] = await Promise.all([spec.stats(env), spec.facets(env)]);
      return Response.json({ stats, facets }, { headers: { "cache-control": "public, max-age=300" } });
    }
    if (pathname === "/api/ask") {
      if (request.method !== "POST") throw new AppError(405, "bad_request", "Send questions with POST.");
      return await ask(spec, request, env, ctx);
    }
    throw new AppError(404, "not_found", "There is nothing at this address.");
  } catch (error) {
    return errorResponse(error);
  }
}

async function ask(spec: AppSpec, request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
  // Cloudflare sets this header itself; a visitor cannot forge it, unlike X-Forwarded-For.
  const { success } = await env.ASK_LIMIT.limit({ key: request.headers.get("cf-connecting-ip") ?? "unknown" });
  if (!success) throw new AppError(429, "rate_limited", "You have asked several questions in the last minute. Wait a moment, then ask again.");

  const { question, filters } = await readQuestion(request, spec.filters);
  if (spec.answer) return spec.answer(env, question, filters, ctx);

  const hits = await spec.retrieve(env, question, filters);
  if (!hits.length) {
    if ((await spec.stats(env)).chunks === 0) throw notReady();
    return eventStream({ type: "sources", sources: [] }, { type: "done", stop_reason: "no_match" });
  }
  // Cloudflare moves bytes through this kind itself. A plain TransformStream runs JavaScript for every piece.
  const { readable, writable } = new IdentityTransformStream();
  ctx.waitUntil(answer(spec, env, question, hits, systemPrompt(spec, spec.note?.(question, filters)), writable));
  return new Response(readable, { headers: SSE_HEADERS });
}

/** Sends the sources at once, then the model's stream untouched. A failure from here on is an event,
 *  because the response has already started. */
async function answer(
  spec: AppSpec, env: Env, question: string, hits: Hit[], system: string, out: WritableStream<Uint8Array>,
): Promise<void> {
  const send = async (bytes: Uint8Array) => {
    const writer = out.getWriter();
    await writer.write(bytes).finally(() => writer.releaseLock());
  };
  try {
    await send(sseBytes({ type: "sources", sources: hits.map((hit, i) => card(spec, hit, i + 1)) }));
    const { first, rest } = await streamAnswer(env, system, userMessage(spec, question, hits));
    await send(first);
    await rest.pipeTo(out, { preventAbort: true, preventClose: true });
  } catch (error) {
    console.error("answer ended early", String(error));
    const { code, message } = error instanceof AppError ? error
      : { code: "cut_off", message: "The answer was cut off because the connection to the AI service dropped." };
    await send(sseBytes({ type: "error", error: { code, message } })).catch(() => {}); // the visitor may have left
  }
  await out.close().catch(() => {});
}

async function readQuestion(request: Request, allowed: string[]): Promise<{ question: string; filters: Filters }> {
  const text = await request.text();
  let body: unknown;
  try {
    body = text.length <= MAX_BODY ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  const { question, filters } = (body ?? {}) as { question?: unknown; filters?: unknown };
  const trimmed = typeof question === "string" ? question.trim() : "";
  if (trimmed.length < 3 || trimmed.length > 1000) {
    throw new AppError(400, "bad_request", "Write a question between 3 and 1,000 characters long.");
  }
  const given = (filters && typeof filters === "object" ? filters : {}) as Record<string, unknown>;
  const kept = allowed.flatMap((key) => {
    const value = Object.hasOwn(given, key) ? given[key] : undefined;
    return typeof value === "string" && value && value.length <= 200 ? [[key, value] as const] : [];
  });
  return { question: trimmed, filters: Object.fromEntries(kept) };
}

/** Chunks start with a "Title | Section" line that helps search. The card shows the title already. */
export const snippet = (content: string, length = 320): string => {
  const text = content.slice(content.indexOf("\n") + 1).trim();
  if (text.length <= length) return text;
  const cut = text.lastIndexOf(" ", length);
  return `${text.slice(0, cut > length / 2 ? cut : length)}…`;
};

const card = (spec: AppSpec, hit: Hit, id: number) => ({
  id,
  title: hit.metadata.title ?? "Untitled",
  url: hit.metadata.url ?? null,
  snippet: snippet(hit.content),
  score: Math.round(hit.score * 1000) / 1000,
  ...spec.card(hit),
});
