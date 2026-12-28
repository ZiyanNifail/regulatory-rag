// Shared file: identical in all five RAG repos. What differs is in index.html, site.css and site.js.
//
// site.js must export details(source, kit): the facts under a source title. The rest is optional:
//   shape(blocks)                 changes the parsed answer before it is drawn
//   setup(kit)                    runs once, before anything else
//   meta({ stats, facets }, kit)  the index's numbers and filter values have arrived
//   asked({ question, filters })  a question is on its way
//   reset(kit)                    the page is back to where it started, ready for a new question
//   changed(state, { done })      sources, steps, tables or text have changed
//   extra(source, kit)            more elements for a source card
//   open(id, from)                a citation was pressed; true means that the site has shown the source itself
// The kit has the helpers below, and repaint(), which draws the answer again once site.js has learned more.
import { citations, parse } from "./markdown.js";
import * as site from "./site.js";
import { newAnswer, outcome, readEvents, reduce } from "./stream.js";

const $ = (id) => document.getElementById(id);
const form = $("ask");
const question = $("question");
const unit = document.body.dataset.unit;
const NEXT = "Ask another question";
let invitation = ""; // what the empty box says before the first question
let running = null;
/** Longer than any normal pause. Without it, an answer that stalls would look busy forever. */
const SILENCE_MS = 60_000;
/** Problems that asking the same question again cannot fix. */
const REWORD = new Set(["no_match", "bad_request", "refusal", "too_long", "daily_limit", "site_limit"]);
/** Limits get a popup as well, because a visitor has to wait before anything works again. */
const LIMITS = { rate_limited: "Too many questions at once", daily_limit: "You have reached today's limit", site_limit: "This site has reached today's limit" };

/** Builds an element. Text always goes in as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false && c !== ""));
  return node;
}
const count = (n) => Number(n).toLocaleString("en-GB");
function date(value) {
  const [, y, m, d] = String(value).match(/^(\d{4})-?(\d{2})-?(\d{2})/) ?? [];
  return y ? new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }) : String(value);
}
const safeUrl = (url) => (/^https?:\/\//.test(url ?? "") ? url : null);
const link = (url, ...text) => (safeUrl(url) ? el("a", { href: url, target: "_blank", rel: "noopener" }, ...text) : el("span", {}, ...text));

// --- answers --------------------------------------------------------------------------------
function inline(nodes, total) {
  return nodes.flatMap((n) => {
    switch (n.type) {
      case "text": return n.value;
      case "code": return el("code", {}, n.value);
      case "break": return el("br");
      case "link": return link(n.href, ...inline(n.inline, total));
      case "claim": return claim(n.id, inline(n.inline, total), total);
      case "pin": return pin(n);
      case "cite": return n.ids.some((id) => id < 1 || id > total) ? `[${n.ids.join(", ")}]` : n.ids.map(cite);
      default: return el(n.type, {}, ...inline(n.inline, total));
    }
  });
}
/** The number of a place on the map, in front of its name. */
function pin({ n, group, name }) {
  const button = el("button", { type: "button", className: `pin g${group}`, ariaLabel: `Show ${name} on the map` }, String(n));
  button.dataset.pin = n;
  return button;
}
/** The words that a citation stands for. site.js decides where they start. */
function claim(id, words, total) {
  if (id < 1 || id > total) return words;
  const span = el("span", { className: `claim c${id}` }, ...words);
  span.dataset.source = id;
  return span;
}
function cite(id) {
  const a = el("a", { className: "cite", href: `#source-${id}` }, `[${id}]`);
  a.dataset.source = id;
  a.setAttribute("aria-label", `Source ${id}`);
  return a;
}
const NUMBER = /^[\s$RM€£+\u2212-]*\d[\d,.\s]*%?$/;
function table(head, rows, plain) {
  const right = head.map((_, c) => rows.length > 0 && rows.every((r) => !plain(r[c]) || NUMBER.test(plain(r[c]))));
  const cell = (tag, content, c) => el(tag, { className: right[c] ? "number" : "" }, ...content);
  return (toNodes) => el("div", { className: "scroll", tabIndex: 0 }, el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h, c) => cell("th", toNodes(h), c)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((v, c) => cell("td", toNodes(v), c)))))));
}
const plainText = (nodes) => nodes.map((n) => n.value ?? (n.inline ? plainText(n.inline) : "")).join("");

function render(blocks, total) {
  return blocks.map((b) => {
    switch (b.type) {
      case "heading": return el(b.level <= 2 ? "h3" : "h4", {}, ...inline(b.inline, total));
      case "pre": return el("pre", {}, el("code", {}, b.value));
      case "rule": return el("hr");
      case "quote": return el("blockquote", {}, ...render(b.blocks, total));
      case "table": return table(b.head, b.rows, plainText)((nodes) => inline(nodes, total));
      case "list": return el(b.ordered ? "ol" : "ul", b.ordered ? { start: b.start } : {}, ...b.items.map((item) =>
        el("li", {}, ...item.flatMap((child, i) => (i === 0 && child.type === "paragraph" ? inline(child.inline, total) : render([child], total))))));
      case "lead": return el("p", { className: "lead" }, ...inline(b.inline, total));
      default: return el("p", {}, ...inline(b.inline, total));
    }
  });
}

function sourceItem(s) {
  const about = site.details(s, kit).filter(Boolean).join(", ");
  const item = el("li", { id: `source-${s.id}`, tabIndex: -1 },
    el("span", { className: "n" }, `[${s.id}]`),
    el("p", { className: "title" }, link(s.url, s.title)),
    about && el("p", { className: "about" }, about),
    s.snippet && el("p", { className: "snippet" }, s.snippet),
    ...(site.extra?.(s, kit) ?? []));
  item.dataset.source = s.id;
  return item;
}

/** While the answer is arriving every source is listed. At the end the unused ones are folded away. */
function showSources(state, done) {
  const sources = state.sources ?? [];
  const used = citations(state.text, sources.length);
  const listed = done ? sources.filter((s) => used.includes(s.id)) : sources;
  const rest = done ? sources.filter((s) => !used.includes(s.id)) : [];
  $("sources").hidden = sources.length === 0;
  $("sources").firstElementChild.hidden = listed.length === 0;
  $("cited").replaceChildren(...listed.map(sourceItem));
  $("uncited").hidden = rest.length === 0;
  $("uncited").querySelector("summary").textContent = `${count(rest.length)} more ${rest.length === 1 ? "source" : "sources"} searched but not cited`;
  $("uncited").querySelector("ol").replaceChildren(...rest.map(sourceItem));
}

function showTables(tables) {
  $("tables").replaceChildren(...tables.map((t) => el("section", { className: "figure" },
    el("h3", {}, link(t.url, t.title)),
    t.note && el("p", {}, t.note),
    table(t.columns, t.rows, (v) => String(v ?? ""))((v) => [String(v ?? "")]))));
}

function showNotice(problem, retry) {
  $("notice").hidden = !problem;
  $("notice").replaceChildren(...(problem ? [problem.message] : []));
  if (problem && retry) $("notice").append(el("button", { type: "button", className: "quiet", onclick: retry }, "Ask again"));
}

/** The popup for a limit. The browser's own dialog keeps the focus in it, and Escape closes it. */
function showLimit({ code, message, retry_at: at }) {
  const close = el("button", { type: "button", className: "close", onclick: () => popup.close() }, "OK");
  const popup = el("dialog", { className: "limit", onclose: () => { popup.remove(); question.focus({ preventScroll: true }); } },
    el("h2", { id: "limit-title" }, LIMITS[code]), el("p", {}, message), at && el("p", {}, again(new Date(at))), close);
  popup.setAttribute("aria-labelledby", "limit-title");
  document.body.append(popup);
  popup.showModal();
}
/** When questions work again, by the visitor's own clock. */
function again(time) {
  const minutes = Math.max(1, Math.ceil((time - Date.now()) / 60_000));
  const wait = minutes < 60 ? `${minutes} ${minutes === 1 ? "minute" : "minutes"}` : `${Math.round(minutes / 60)} ${Math.round(minutes / 60) === 1 ? "hour" : "hours"}`;
  return `You can ask again in about ${wait}, at ${time.toLocaleTimeString("en-GB", { hour: "numeric", minute: "2-digit", hour12: true })}.`;
}

// --- asking ---------------------------------------------------------------------------------
function busy(on) {
  $("submit").textContent = on ? "Stop" : "Ask";
  document.querySelector(".progress").hidden = !on;
  $("answer").setAttribute("aria-busy", String(on));
}

function read() {
  const data = new FormData(form);
  return { question: data.get("question"), filters: Object.fromEntries([...data].filter(([key, value]) => key !== "question" && value)) };
}

async function ask(asked = read()) {
  running?.abort();
  const control = (running = new AbortController());
  document.body.classList.add("asked");
  $("start").hidden = true;
  $("result").hidden = false;
  $("copy").hidden = true;
  showNotice(null);
  const state = newAnswer();
  $("asked").textContent = asked.question.trim(); // so that the box is free for the next one
  question.value = "";
  $("fresh").hidden = false;
  if (question.placeholder !== NEXT) [invitation, question.placeholder] = [question.placeholder, NEXT];
  if (matchMedia("(pointer: coarse)").matches) question.blur(); // the keyboard would cover the answer
  $("answer").replaceChildren();
  showTables([]);
  showSources(state, false);
  $("status").textContent = `Searching the ${unit}`;
  busy(true);
  fit();
  toTop();
  site.asked?.(asked);

  let frame = 0;
  const paint = () => {
    frame = 0;
    const blocks = parse(state.text);
    $("answer").replaceChildren(...render(site.shape?.(blocks) ?? blocks, state.sources?.length ?? 0));
    site.changed?.(state, { done: false });
    if (state.text) $("status").textContent = "";
  };
  kit.repaint = paint;
  let problem = null;
  let [silent, timer] = [false, 0];
  const alive = () => {
    clearTimeout(timer);
    timer = setTimeout(() => { silent = true; control.abort(); }, SILENCE_MS);
  };
  try {
    alive();
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(asked),
      signal: control.signal,
    });
    if (!resp.ok) {
      const body = await resp.json().catch(() => null);
      problem = body?.error ?? { code: "failed", message: "The server did not respond properly. Try again in a moment." };
    } else {
      for await (const event of readEvents(resp.body)) {
        if (running !== control) break;
        alive();
        reduce(state, event);
        if (event.type === "sources") {
          showSources(state, false);
          $("status").textContent = `Reading ${count(event.sources.length)} ${event.sources.length === 1 ? "source" : "sources"}`;
        } else if (event.type === "step") $("status").textContent = event.text;
        else if (event.type === "table") showTables(state.tables);
        else frame ||= requestAnimationFrame(() => running === control && paint());
        if (!frame) site.changed?.(state, { done: false });
      }
      problem = outcome(state);
    }
  } catch (error) {
    if (control.signal.aborted && !silent) problem = { code: "stopped", message: "You stopped this answer." };
    else problem = state.sources ? outcome(state) : { code: "offline", message: "The question could not be sent. Check your connection, then ask again." };
  }
  clearTimeout(timer);
  if (running !== control) return; // a newer question has taken over the page
  running = null;
  cancelAnimationFrame(frame);
  paint();
  showSources(state, true);
  site.changed?.(state, { done: true });
  $("status").textContent = "";
  showNotice(problem, REWORD.has(problem?.code) ? null : () => ask(asked));
  $("copy").hidden = !state.text.trim();
  $("copy").onclick = () => copy(asked.question, state);
  busy(false);
  if (problem?.code in LIMITS) {
    if (!question.value) question.value = asked.question; // nothing was answered, so the question is not lost
    fit();
    showLimit(problem);
  }
}

/** Clears the question, the answer and the filters. */
function reset() {
  running?.abort();
  running = null;
  busy(false);
  document.body.classList.remove("asked");
  $("start").hidden = false;
  $("result").hidden = true;
  $("fresh").hidden = true;
  question.placeholder = invitation || question.placeholder;
  form.reset();
  for (const select of form.querySelectorAll("select")) select.dispatchEvent(new Event("change", { bubbles: true }));
  site.reset?.(kit);
  fit();
  toTop();
  question.focus({ preventScroll: true });
}

/** The question is asked from the foot of the page, and its answer starts at the top. */
function toTop() {
  scrollTo(0, 0);
  document.querySelector("main").scrollTop = 0;
}

async function copy(asked, state) {
  const used = citations(state.text, state.sources?.length ?? 0);
  const sources = (state.sources ?? []).filter((s) => used.includes(s.id)).map((s) => `[${s.id}] ${s.title}${safeUrl(s.url) ? ` ${s.url}` : ""}`);
  try {
    await navigator.clipboard.writeText([asked, state.text.trim(), sources.length ? `Sources\n${sources.join("\n")}` : ""].filter(Boolean).join("\n\n"));
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Copying is blocked in this browser";
  }
  setTimeout(() => ($("copy").textContent = "Copy answer"), 2500);
}

function fit() {
  question.style.height = "auto";
  question.style.height = `${question.scrollHeight + 2}px`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) running.abort();
  else ask();
});
$("fresh").addEventListener("click", reset);
question.addEventListener("input", fit);
addEventListener("resize", fit);
question.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!running) form.requestSubmit();
});
$("start").addEventListener("click", ({ target }) => {
  const example = target.closest(".examples button");
  if (!example) return;
  question.value = example.textContent;
  ask();
});

// --- citations and sources point at each other -------------------------------------------------
function mark(id, on) {
  for (const node of $("result").querySelectorAll(`[data-source="${id}"]`)) node.classList.toggle("on", on);
}
for (const [enter, leave] of [["pointerover", "pointerout"], ["focusin", "focusout"]]) {
  $("result").addEventListener(enter, ({ target }) => mark(target.closest("[data-source]")?.dataset.source, true));
  $("result").addEventListener(leave, ({ target }) => mark(target.closest("[data-source]")?.dataset.source, false));
}
$("answer").addEventListener("click", (event) => {
  const from = event.target.closest(".cite");
  if (!from) return;
  event.preventDefault();
  const source = $(`source-${from.dataset.source}`);
  if (!source || site.open?.(Number(from.dataset.source), from)) return;
  source.querySelector(".back")?.remove();
  source.append(el("button", { type: "button", className: "quiet back", onclick: (e) => { e.target.remove(); from.focus(); from.scrollIntoView({ block: "center" }); } }, "Back to the answer"));
  source.focus({ preventScroll: true });
  source.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
});

// --- page setup -----------------------------------------------------------------------------
async function loadMeta() {
  const resp = await fetch("/api/meta").catch(() => null);
  const body = await resp?.json().catch(() => null);
  if (!resp?.ok || !body?.stats) {
    $("stats").textContent = body?.error?.message ?? "";
    return;
  }
  const { stats, facets } = body;
  site.meta?.(body, kit);
  $("stats").textContent = stats.documents ? `${count(stats.documents)} ${unit}, updated ${date(stats.updated_at)}` : "No data loaded yet";
  for (const select of form.querySelectorAll("select")) {
    const values = facets[select.name] ?? [];
    select.append(...values.map((value) => el("option", { value }, value)));
    select.closest(".pick").hidden = values.length === 0;
  }
}

const kit = { $, el, link, date, count, fit, repaint() {} };
site.setup?.(kit);
loadMeta();
fit();
document.fonts?.ready.then(fit);
