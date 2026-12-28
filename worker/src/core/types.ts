// Shared file: identical in all five RAG repos.
export interface Env {
  AI: Ai;
  ASSETS: Fetcher;
  ASK_LIMIT: RateLimit;
  SUPABASE_URL: string;
  /** Publishable key. It can only run this app's read functions. */
  SUPABASE_KEY: string;
}

/** A passage from the index. `score` is always cosine similarity; the order of a list is its ranking. */
export interface Hit {
  id: string;
  content: string;
  metadata: Record<string, unknown>;
  score: number;
}

export interface Stats {
  chunks: number;
  documents: number;
  updated_at: string | null;
}

export type Filters = Record<string, string>;

/** Everything that differs between the five apps. */
export interface AppSpec {
  /** Who the assistant is and any rules for this subject. Shared rules are added after it. */
  persona: string;
  /** Filter keys a visitor may send. Anything else is dropped. */
  filters: string[];
  /** The most questions a day, for each visitor and for the whole site. All sites share one AI allowance, so no
   *  site may use up more than about half of it. `name` keeps this site's count apart in a shared database. */
  daily: { name: string; visitor: number; site: number };
  /** Finds passages, best first. Return nothing when nothing is relevant enough. */
  retrieve(env: Env, question: string, filters: Filters): Promise<Hit[]>;
  /** Extra fields for a source card, added to id, title, url, snippet and score. */
  card(hit: Hit): Record<string, unknown>;
  facets(env: Env): Promise<Record<string, string[]>>;
  stats(env: Env): Promise<Stats>;
  /** The text the model sees for a passage. Defaults to its content. */
  context?(hit: Hit): string;
  /** Something the model must know about this one search, such as a filter that left part of the question out. */
  note?(question: string, filters: Filters): string | undefined;
  /** Replaces the whole retrieve-then-answer flow. Used by the agent app. */
  answer?(env: Env, question: string, filters: Filters, ctx: ExecutionContext): Promise<Response>;
}
