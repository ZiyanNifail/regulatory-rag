// What only RegRadar's page does: the folder with its topic tabs, the memo's header and the stamps.
import { FILES, fileOf, stamps } from "./files.js";
import { citations } from "./markdown.js";
export { splitLead as shape } from "./markdown.js";

// Comment periods end by the clock in Washington. sv-SE writes dates as 2026-12-24.
export const today = () => new Intl.DateTimeFormat("sv-SE", { timeZone: "America/New_York", dateStyle: "short" }).format(new Date());

export const details = (source, { date }) => [
  source.type,
  ...(source.agencies ?? []),
  source.published && `published ${date(source.published)}`,
  source.other_dates && "more dates in the document",
];

export const extra = (source, { el }) => {
  const marks = stamps(source, today());
  return marks.length ? [el("p", { className: "stamps" }, ...marks.map(({ tone, text, day }) =>
    el("span", { className: `stamp ${tone}` }, `${text} ${short(day)}`)))] : [];
};
const short = (day) => new Date(`${day}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

const HOME = ["#topic", "#about", "#start .examples"];
const OTHER = { name: "Your question" };
let kit;
let answered = null; // the file that holds the current answer
let home = []; // what the page shows before a file is picked

export function setup(tools) {
  kit = tools;
  home = HOME.map((part) => [part, [...document.querySelector(part).childNodes]]);
  drawTabs(null);
}

function drawTabs(current) {
  const { $, el } = kit;
  const files = answered === OTHER ? [OTHER, ...FILES] : FILES;
  $("tabs").replaceChildren(...files.map((file) => {
    const tab = el("button", { type: "button", onclick: () => show(file) }, file.name);
    if (file === current) tab.setAttribute("aria-current", "true");
    return tab;
  }));
}

/** The file with the answer shows the answer. The others show what to ask. */
function show(file) {
  const { $, el } = kit;
  drawTabs(file);
  const tab = $("tabs").querySelector("[aria-current]");
  tab.focus({ preventScroll: true });
  $("tabs").scrollLeft = tab.offsetLeft - 16;
  $("result").hidden = file !== answered;
  $("start").hidden = file === answered;
  if (file === answered) return;
  $("topic").textContent = file.name;
  $("about").textContent = "Rules and proposed rules on this topic from the last 120 days.";
  $("start").querySelector(".examples").replaceChildren(...file.questions.map((q) => el("li", {}, el("button", { type: "button" }, q))));
}

export function asked({ question }) {
  answered = fileOf(question) ?? OTHER;
  drawTabs(answered);
  const { $, date } = kit;
  $("tabs").scrollLeft = $("tabs").querySelector("[aria-current]").offsetLeft - 16;
  $("agencies").hidden = true;
  $("today").textContent = date(today());
}

export function reset() {
  answered = null;
  for (const [part, nodes] of home) document.querySelector(part).replaceChildren(...nodes);
  drawTabs(null);
  kit.$("tabs").scrollLeft = 0;
}

export function changed(state, { done }) {
  if (!done) return;
  const { $ } = kit;
  const used = citations(state.text, state.sources?.length ?? 0);
  // An office comes with the department it belongs to, so a few documents can name many agencies.
  const names = [...new Set((state.sources ?? []).filter((s) => used.includes(s.id)).flatMap((s) => s.agencies ?? []))];
  $("agencies").hidden = names.length === 0;
  $("agencies").querySelector("dd").textContent = names.length > 4 ? `${names.slice(0, 3).join("; ")} and ${names.length - 3} more` : names.join("; ");
}
