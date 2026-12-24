// Shared file: identical in all five RAG repos.
import { AppError } from "./http";
import type { Env, Hit } from "./types";

const TIMEOUT_MS = 10_000;

/** Calls a read-only SQL function through the Supabase REST API. Passing faults are retried once. */
export async function rpc<T>(env: Env, fn: string, args: object): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    let failure: string;
    let status = 0;
    try {
      const resp = await fetch(`${env.SUPABASE_URL}/rest/v1/rpc/${fn}`, {
        method: "POST",
        headers: { apikey: env.SUPABASE_KEY, "content-type": "application/json" },
        body: JSON.stringify(args),
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
      if (resp.ok) return (await resp.json()) as T;
      status = resp.status;
      failure = `HTTP ${status}: ${(await resp.text()).slice(0, 300)}`;
    } catch (error) {
      failure = String(error);
    }
    const passing = status === 0 || status === 502 || status === 503 || status === 504;
    if (passing && attempt === 1) continue;
    console.error(`database function ${fn} failed`, failure);
    if (status === 404) throw notReady();
    if (status === 540) {
      throw new AppError(503, "db_asleep", "The database is paused after a quiet week. It has to be restarted before search works.");
    }
    throw new AppError(502, "search_failed", "The search index did not respond. Try again in a moment.");
  }
}

export const notReady = () =>
  new AppError(503, "not_ready", "The index is empty because no data has been loaded yet. Check back after the next update.");

/** Text form of a vector, as the SQL functions expect it. */
export const vectorText = (vector: number[]): string => `[${vector.join(",")}]`;

/** Drops passages too far from the question to be worth showing. */
export const relevant = (hits: Hit[], floor: number): Hit[] => hits.filter((h) => h.score >= floor);
