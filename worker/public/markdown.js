// Turns the markdown the model writes into plain data. Shared file: identical in all five RAG repos.
// The page builds elements from that data, so nothing in an answer can become HTML.

const INLINE = new RegExp([
  /\\(?<escaped>[\\`*_{}[\]()#+.!|-])/,
  /`(?<code>[^`]+)`/,
  /\*\*(?<strong>(?=\S).+?(?<=\S))\*\*/,
  /\*(?<em>(?=[^\s*]).+?(?<=[^\s*]))\*(?!\*)/,
  /(?<![\p{L}\p{N}_])_(?<under>(?=[^\s_]).+?(?<=[^\s_]))_(?![\p{L}\p{N}_])/,
  /\[(?<label>[^\][]+)\]\((?<href>https?:\/\/[^\s)]+)\)/,
  /\[(?<cite>\d{1,2}(?:\s*[,\u2013-]\s*\d{1,2})*)\](?!\()/,
  /(?<br><br\s*\/?>)/,
].map((r) => r.source).join("|"), "gu");

function citeIds(source) {
  return source.split(",").flatMap((part) => {
    const [from, to = from] = part.split(/[\u2013-]/).map(Number);
    return Array.from({ length: Math.max(1, Math.min(to - from + 1, 20)) }, (_, i) => from + i);
  });
}

function inline(source) {
  const out = [];
  const push = (value) => {
    if (!value) return;
    if (out.at(-1)?.type === "text") out.at(-1).value += value;
    else out.push({ type: "text", value });
  };
  let last = 0;
  for (const match of source.matchAll(INLINE)) {
    const g = match.groups;
    push(source.slice(last, match.index));
    last = match.index + match[0].length;
    if (g.escaped) push(g.escaped);
    else if (g.code) out.push({ type: "code", value: g.code });
    else if (g.strong) out.push({ type: "strong", inline: inline(g.strong) });
    else if (g.em || g.under) out.push({ type: "em", inline: inline(g.em ?? g.under) });
    else if (g.href) out.push({ type: "link", href: g.href, inline: inline(g.label) });
    else if (g.cite) out.push({ type: "cite", ids: citeIds(g.cite) });
    else out.push({ type: "break" });
  }
  push(source.slice(last));
  return out;
}

const ITEM = /^(\s*)([-*+]|\d{1,3}[.)])\s+(.*)$/;
const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const indentOf = (line) => line.length - line.trimStart().length;
const startsTable = (lines, i) => lines[i].includes("|") && lines[i + 1]?.includes("|") && DIVIDER.test(lines[i + 1]);
const startsBlock = (lines, i) => /^\s*(#{1,6}\s|```|>)/.test(lines[i]) || ITEM.test(lines[i]) || startsTable(lines, i);
const cells = (line) => line.trim().replace(/^\||(?<!\\)\|$/g, "").split(/(?<!\\)\|/).map((cell) => inline(cell.trim()));

function list(lines, start) {
  const [, lead, marker] = lines[start].match(ITEM);
  const ordered = /\d/.test(marker);
  const items = [];
  let i = start;
  while (i < lines.length) {
    const match = lines[i].match(ITEM);
    if (!match || match[1].length > lead.length + 1 || match[1].length < lead.length || /\d/.test(match[2]) !== ordered) break;
    const own = [match[3]];
    for (i++; i < lines.length; i++) {
      if (!lines[i].trim()) {
        const next = lines.slice(i).find((l) => l.trim());
        if (!next || indentOf(next) <= lead.length) break;
        own.push("");
      } else if (indentOf(lines[i]) > lead.length + 1) {
        own.push(lines[i].slice(Math.min(indentOf(lines[i]), match[0].length - match[3].length)));
      } else if (startsBlock(lines, i) || !lines[i - 1].trim()) {
        break;
      } else {
        own.push(lines[i].trim());
      }
    }
    items.push(blocks(own));
    while (i < lines.length && !lines[i].trim() && ITEM.test(lines.slice(i).find((l) => l.trim()) ?? "")) i++;
  }
  return [{ type: "list", ordered, start: ordered ? parseInt(marker, 10) : 1, items }, i];
}

function blocks(lines) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const heading = line.match(/^\s*(#{1,6})\s+(.*?)\s*#*$/);
    if (!line.trim()) {
      i++;
    } else if (/^\s*```/.test(line)) {
      const end = lines.findIndex((l, j) => j > i && /^\s*```/.test(l));
      const stop = end < 0 ? lines.length : end;
      out.push({ type: "pre", value: lines.slice(i + 1, stop).join("\n") });
      i = stop + 1;
    } else if (heading) {
      out.push({ type: "heading", level: heading[1].length, inline: inline(heading[2]) });
      i++;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.push({ type: "rule" });
      i++;
    } else if (/^\s*>/.test(line)) {
      const quoted = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quoted.push(lines[i++].replace(/^\s*>\s?/, ""));
      out.push({ type: "quote", blocks: blocks(quoted) });
    } else if (startsTable(lines, i)) {
      const head = cells(line);
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) {
        const row = cells(lines[i]);
        rows.push(head.map((_, column) => row[column] ?? []));
      }
      out.push({ type: "table", head, rows });
    } else if (ITEM.test(line)) {
      const [block, next] = list(lines, i);
      out.push(block);
      i = next;
    } else {
      const own = [line.trim()];
      for (i++; i < lines.length && lines[i].trim() && !startsBlock(lines, i); i++) own.push(lines[i].trim());
      out.push({ type: "paragraph", inline: inline(own.join("\n")) });
    }
  }
  return out;
}

export const parse = (markdown) => blocks(markdown.replace(/\r\n?/g, "\n").split("\n"));

/** The sources an answer cites, in the order it first mentions them. */
export function citations(markdown, count) {
  const found = [...markdown.matchAll(INLINE)].flatMap((m) => {
    if (m.groups.cite) return citeIds(m.groups.cite);
    const nested = m.groups.strong ?? m.groups.em ?? m.groups.under;
    return nested ? citations(nested, count) : [];
  });
  return [...new Set(found)].filter((id) => id >= 1 && id <= count);
}
