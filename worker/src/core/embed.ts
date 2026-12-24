// Shared file: identical in all five RAG repos.
import { AppError } from "./http";
import { aiError } from "./llm";
import type { Env } from "./types";

/** Must match EMBED_MODEL and EMBED_DIM in app/config.py, which index the documents. */
const MODEL = "@cf/baai/bge-m3";
const DIMENSIONS = 1024;

export async function embedTexts(env: Env, texts: string[]): Promise<number[][]> {
  for (let attempt = 1; ; attempt++) {
    try {
      const { data } = (await env.AI.run(MODEL, { text: texts })) as { data?: number[][] };
      if (data?.length !== texts.length || data.some((v) => v.length !== DIMENSIONS)) {
        throw new Error(`expected ${texts.length} vectors of ${DIMENSIONS} dimensions`);
      }
      return data;
    } catch (error) {
      const text = String(error);
      const known = aiError(error);
      if (known.code === "quota") {
        console.error("embedding allowance used up", text);
        throw known;
      }
      if (attempt === 1) continue;
      console.error("embedding failed", text);
      throw new AppError(502, "search_failed", "The question could not be searched. Try again in a moment.");
    }
  }
}
