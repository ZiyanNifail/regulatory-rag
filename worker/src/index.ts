import { handle } from "./core/ask";
import { rpc, vectorText } from "./core/db";
import { embedTexts } from "./core/embed";
import type { AppSpec, Env, Filters, Hit, Stats } from "./core/types";

const TABLE = "federal_register_chunks";
const PASSAGES = 8;
/** Lowest cosine similarity worth showing. Related bge-m3 pairs score about 0.5 to 0.85, unrelated ones 0.25 to 0.35. */
const RELEVANCE_FLOOR = 0.4;

/** Document numbers, dockets, CFR sections and control numbers: "2026-25906", "1506-AB41", "1010.230", "3A090". */
const identifiers = (question: string): string[] =>
  question.toUpperCase().split(/[^\w.-]+/).map((word) => word.replace(/^[.-]+|[.-]+$/g, ""))
    .filter((word) => (word.match(/\d/g)?.length ?? 0) >= 3 && /[A-Z.-]/.test(word) && !/^\d{4}-\d\d-\d\d$/.test(word));

/** Sharing words is not enough to be relevant, so passages found by keywords must reach the floor too. The
 *  exception is one that holds an identifier from the question: there an exact match says more than similarity. */
function relevant(hits: Hit[], question: string): Hit[] {
  const named = identifiers(question);
  return hits.filter((hit) => hit.score >= RELEVANCE_FLOOR || named.some((id) => hit.content.toUpperCase().includes(id)));
}

const NEWEST = /\b(newest|latest|most recent(ly)?)\b/i;
const PROPOSED = /\bpropos(ed (final )?rules?|als?)\b/i;
const FINAL = /(?<!proposed )\bfinal rules?\b/i;
/** "Which rules close for comment soon?" asks for a list. "When do comments close on the LNG rule?" does not. */
const CLOSING = /(?=.*\bcomments?\b)(?=.*\b(soon(est)?|next|upcoming|still open|open for|this (week|month))\b)/i;
/** Since October 2026 federal documents call artificial intelligence "Super Intelligence" (Executive Order 14434). */
const AI = /\b(artificial intelligence|AI)\b/i;
const withNewName = (question: string): string =>
  AI.test(question) && !/super intelligence/i.test(question) ? `${question} (super intelligence, SI)` : question;
/** Words that ask for a list, its order or its dates. What is left is the subject. */
const NOT_SUBJECT = /\b(newest|latest|most recent(ly)?|recent(ly)?|proposed|proposals?|final|rules?|regulations?|documents?|published|issued|their|comments?|deadlines?|periods?|dates?|summari[sz]e|list|show|give|tell)\b/gi;
const NOT_SUBJECT_OF_CLOSING = /\b(clos(e|es|ing)|end(s|ing)?|due|open|still|soon(est)?|next|upcoming|coming|week|month|public|proposal|periods?)\b/gi;

interface Search { query_text: string; filter: Filters; newest: boolean; closing_from?: string }

/** A question for the newest documents gets the relevant ones in order of date, of the type it names. One for
 *  the next comment deadlines gets those that are still open, nearest deadline first. */
function search(question: string, filters: Filters): Search {
  if (CLOSING.test(question)) {
    return { query_text: question.replace(NOT_SUBJECT, " ").replace(NOT_SUBJECT_OF_CLOSING, " "), filter: filters, newest: false, closing_from: today() };
  }
  if (!NEWEST.test(question)) return { query_text: question, filter: filters, newest: false };
  const [proposed, final] = [PROPOSED.test(question), FINAL.test(question)];
  const type: Filters = proposed === final ? {} : { type: proposed ? "Proposed rule" : "Rule" };
  return { query_text: question.replace(NOT_SUBJECT, " "), filter: { ...type, ...filters }, newest: true };
}

/** Comment periods end by the clock in Washington. sv-SE writes dates as 2026-12-23. */
const WASHINGTON = new Intl.DateTimeFormat("sv-SE", { timeZone: "America/New_York", dateStyle: "short" });
const today = (): string => WASHINGTON.format(new Date());

/** What the register's own record says, then the passage without its header line. */
function context({ content, metadata: m }: Hit): string {
  const deadline = m.comments_close_on ? `${m.comments_close_on} (${String(m.comments_close_on) < today() ? "closed" : "still open"})`
    : m.type === "Proposed rule" && !m.dates && "no date on record";
  return [
    `Type: ${m.type}${m.action ? ` (${m.action})` : ""}`,
    `Agencies: ${(m.agencies as string[]).join(", ")}`,
    `Published: ${[m.published, m.citation, `FR Doc. ${m.document_number}`].filter(Boolean).join(", ")}`,
    deadline && `Comments close: ${deadline}`,
    m.effective_on && `In force from: ${m.effective_on}`,
    m.dates && `Dates as printed: ${m.dates}`,
    m.trimmed && "Only parts of this long document are in the index.",
    `Text: ${content.slice(content.indexOf("\n") + 1)}`,
  ].filter(Boolean).join("\n");
}

export const spec: AppSpec = {
  persona: `You are RegRadar. You explain recent US Federal Register rules and proposed rules in plain English to compliance, legal and policy teams.
Say what each rule or proposal does, who it applies to, and its key dates. Name the agency. Keep rules and proposed rules apart: a proposed rule is not in force.
Each source starts with facts from the register's own record. Take the type, agencies and dates from those lines. Where "Dates as printed" says more than the other dates or differs from them, follow it: parts of a rule can take effect or need compliance later. If another source extends a deadline, give the later date.
Text after "to read as follows" restates a whole paragraph, most of which may be old. Say what it is about, not that all of it is new.
Skip sources that are not about the subject of the question, even if they share words with it.
Since October 2026 federal documents say "Super Intelligence" or "SI" for artificial intelligence (Executive Order 14434). Treat them as the same thing and use the visitor's word. A document that only mentions that change of name is not about artificial intelligence.
The sources are the passages that match the question best, not every document in the register. When asked for the newest documents or for a full list, say that the list covers only the sources you were given.
End with this line on its own, translated when the question is not in English: "Verify against the official edition on govinfo.gov before relying on this."`,
  filters: ["agency", "type", "year"],
  daily: { name: "regradar", visitor: 15, site: 80 },
  async retrieve(env, asked, filters) {
    const question = withNewName(asked);
    const [vector] = await embedTexts(env, [question]);
    const hits = await rpc<Hit[]>(env, `${TABLE}_search`, {
      query_embedding: vectorText(vector!), match_count: 3 * PASSAGES, ...search(question, filters),
    });
    return relevant(hits, question).slice(0, PASSAGES);
  },
  context,
  card: ({ metadata: m }) => ({
    type: m.type, agencies: m.agencies, published: m.published, effective_on: m.effective_on, comments_close_on: m.comments_close_on,
    other_dates: m.other_dates,
  }),
  facets: (env) => rpc<Record<string, string[]>>(env, `${TABLE}_facets`, {}),
  stats: (env) => rpc<Stats>(env, `${TABLE}_stats`, {}),
};

export default {
  fetch: (request, env, ctx) => handle(spec, request, env, ctx),
} satisfies ExportedHandler<Env>;
