// Shared file: identical in all five RAG repos.
import { rpc } from "./db";
import { AppError } from "./http";
import type { AppSpec, Env } from "./types";

/** Who is asking. An IPv6 visitor has a whole /64 to pick addresses from, so only that half counts. */
export function visitor(request: Request): string {
  // Cloudflare sets this header itself; a visitor cannot forge it, unlike X-Forwarded-For.
  const ip = request.headers.get("cf-connecting-ip") ?? "unknown";
  if (!ip.includes(":")) return ip;
  const [head = "", tail] = ip.toLowerCase().split("::");
  const groups = head ? head.split(":") : [];
  if (tail !== undefined) {
    const last = tail ? tail.split(":") : [];
    while (groups.length + last.length < 8) groups.push("0");
    groups.push(...last);
  }
  return `${groups.slice(0, 4).map((g) => g.replace(/^0+(?=.)/, "")).join(":")}::/64`;
}

/** At most a few questions a minute, checked before anything else is done. */
export async function limitPerMinute(request: Request, env: Env): Promise<void> {
  const { success } = await env.ASK_LIMIT.limit({ key: visitor(request) });
  if (!success) throw new AppError(429, "rate_limited", "You have asked several questions in the last minute. Wait a moment, then ask again.");
}

/** Counts the question against today's limits, and refuses it once one of them is used up. */
export async function limitPerDay({ daily }: AppSpec, request: Request, env: Env): Promise<void> {
  const now = new Date();
  const result = await rpc<string>(env, "rag_count_question", {
    site: daily.name,
    visitor: await pseudonym(env, now, visitor(request)),
    visitor_limit: daily.visitor,
    site_limit: daily.site,
  });
  if (result === "ok") return;
  const midnight = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1)).toISOString();
  if (result === "visitor") {
    throw new AppError(429, "daily_limit", `You, or someone on the same network, have asked ${daily.visitor} questions here today. That is the daily limit for each visitor.`, midnight);
  }
  throw new AppError(429, "site_limit", "This site has answered all the questions it can for today.", midnight);
}

/** The database gets a keyed hash that is different every day, so it never holds an address. */
async function pseudonym(env: Env, now: Date, who: string): Promise<string> {
  const bytes = (text: string) => new TextEncoder().encode(text);
  const key = await crypto.subtle.importKey("raw", bytes(env.SUPABASE_KEY), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const hash = await crypto.subtle.sign("HMAC", key, bytes(`${now.toISOString().slice(0, 10)} ${who}`));
  return [...new Uint8Array(hash).slice(0, 16)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
