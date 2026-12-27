// The files on the desk: the topics that the index covers (TOPICS in app/sources.py), with questions to try.
// `match` recognises a question about the topic, so that its answer lands in the right file.
export const FILES = [
  { name: "Artificial intelligence", match: /\b(?:artificial|super) intelligence\b|\bAI\b|\bmachine learning\b|\balgorithm/i, questions: [
    "Summarise the newest proposed rules on artificial intelligence and their comment deadlines.",
    "Which final rules mention artificial intelligence, and what do they require?",
    "What do agencies ask the public about their use of AI?",
  ] },
  { name: "Cyber incidents", match: /\bcyber|\bdata breach|\bsecurity incident|\bincident report/i, questions: [
    "What recent rules affect how companies report cybersecurity incidents?",
    "How soon must a cyber incident be reported, and to which agency?",
    "Which proposed cybersecurity rules are still open for comments?",
  ] },
  { name: "Data privacy", match: /\bprivacy\b|\bpersonal(?:ly identifiable)? (?:data|information)\b|\bconsumer data\b/i, questions: [
    "What do recent rules say about consumer data privacy?",
    "Which proposals change how companies handle personal information?",
    "What are the newest privacy rules and when do they take effect?",
  ] },
  { name: "Money laundering", match: /\bmoney[- ]launder|\bAML\b|\bbank secrecy\b|\bBSA\b|\bsuspicious activit/i, questions: [
    "Which agencies proposed changes to anti-money laundering requirements, and what do they require?",
    "What do recent rules say about suspicious activity reports?",
    "Which money laundering proposals are still open for comments?",
  ] },
  { name: "Export controls", match: /\bexport control|\bsemiconductor|\bentity list\b|\bECCN|\bEAR\b/i, questions: [
    "What do recent export control rules say about advanced semiconductors?",
    "Which countries were affected by the latest export control rules?",
    "What changed on the Entity List recently?",
  ] },
  { name: "Climate disclosure", match: /\bclimate\b|\bgreenhouse|\bemissions?\b/i, questions: [
    "What do recent rules require on climate disclosure?",
    "Which rules or proposals cover greenhouse gas reporting?",
    "What are the newest climate rules and their deadlines?",
  ] },
];

/** The file a question belongs in: the topic it names first. Undefined when it names none. */
export const fileOf = (question) => FILES.map((file) => ({ file, at: question.search(file.match) }))
  .filter(({ at }) => at >= 0).sort((a, b) => a.at - b.at)[0]?.file;

/** The dates of a document that a reader must act on, as stamps. `today` and the dates are written 2026-12-24. */
export function stamps({ comments_close_on: closes, effective_on: starts }, today) {
  return [
    closes && (closes < today ? { tone: "past", text: "Comments closed", day: closes } : { tone: "act", text: "Comment by", day: closes }),
    starts && { tone: "law", text: starts > today ? "In force from" : "In force since", day: starts },
  ].filter(Boolean);
}
