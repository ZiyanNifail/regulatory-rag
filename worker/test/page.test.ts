// Shared file: identical in all five RAG repos.
import { describe, expect, it } from "vitest";
import { citations, parse, splitLead } from "../public/markdown.js";
import { newAnswer, outcome, readEvents, reduce } from "../public/stream.js";
import { modelStream } from "./helpers";

const text = (value: string) => ({ type: "text", value });
const para = (...inline: object[]) => ({ type: "paragraph", inline });

describe("markdown", () => {
  it("reads emphasis, code, links and citations", () => {
    expect(parse("Take **5 mg** [1][2], *not* `10` ([label](https://a.org/x)).")).toEqual([para(
      text("Take "), { type: "strong", inline: [text("5 mg")] }, text(" "), { type: "cite", ids: [1] }, { type: "cite", ids: [2] },
      text(", "), { type: "em", inline: [text("not")] }, text(" "), { type: "code", value: "10" }, text(" ("),
      { type: "link", href: "https://a.org/x", inline: [text("label")] }, text(")."),
    )]);
  });

  it("reads grouped citations", () => {
    expect(parse("a [1, 3]")).toEqual([para(text("a "), { type: "cite", ids: [1, 3] })]);
    expect(parse("a [2-4]")).toEqual([para(text("a "), { type: "cite", ids: [2, 3, 4] })]);
  });

  it("leaves HTML, unsafe links and lone symbols as text", () => {
    for (const raw of ["<img src=x onerror=alert(1)>", "[x](javascript:alert(1))", "5 * 3 * 2", "u_rate and p_value", "< 30 mL/min"]) {
      expect(parse(raw)).toEqual([para(text(raw))]);
    }
  });

  it("reads headings, nested lists and text after a list", () => {
    const blocks = parse("## Doses\n1. First\n   - inner **b**\n2. Second\n\nAfter");
    expect(blocks.map((b: any) => b.type)).toEqual(["heading", "list", "paragraph"]);
    const list: any = blocks[1];
    expect(list.ordered).toBe(true);
    expect(list.items).toHaveLength(2);
    expect(list.items[0].map((b: any) => b.type)).toEqual(["paragraph", "list"]);
  });

  it("keeps the number an ordered list starts from", () => {
    expect((parse("3. c\n4. d")[0] as any).start).toBe(3);
  });

  it("reads tables, including escaped bars and short rows", () => {
    expect(parse("| a | b |\n|---|:-:|\n| 1 \\| 2 | x |\n| 3 |")).toEqual([{
      type: "table", head: [[text("a")], [text("b")]], rows: [[[text("1 | 2")], [text("x")]], [[text("3")], []]],
    }]);
  });

  it("copes with every prefix of an answer that is still arriving", () => {
    const full = "# T\n\n**b** [1]\n\n- a\n  - b\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\ncode\n```\n> q";
    for (let i = 0; i <= full.length; i++) expect(() => parse(full.slice(0, i))).not.toThrow();
  });

  it("lists cited sources in the order they appear, ignoring numbers that match no source", () => {
    expect(citations("x [3] y [1][3] z [12] in [2024]", 8)).toEqual([3, 1]);
  });
});

describe("the first sentence as a headline", () => {
  const lead = (markdown: string) => splitLead(parse(markdown));

  it("is split from the rest of its paragraph, with its citation", () => {
    expect(lead("It is **RM3.37** a litre [1]. It was less [2].\n\nMore")).toEqual([
      { type: "lead", inline: [text("It is "), { type: "strong", inline: [text("RM3.37")] }, text(" a litre "), { type: "cite", ids: [1] }, text(".")] },
      para(text("It was less "), { type: "cite", ids: [2] }, text(".")),
      para(text("More")),
    ]);
    expect(lead("Yes. [1]")).toEqual([{ type: "lead", inline: [text("Yes. "), { type: "cite", ids: [1] }] }]);
  });

  it("does not stop at a shortened word or a decimal", () => {
    expect((lead("Ask Dr. Lee about 2.5 mg, e.g. at noon. Then rest.")[0] as any).inline).toEqual([text("Ask Dr. Lee about 2.5 mg, e.g. at noon.")]);
  });

  it("leaves long sentences and other beginnings alone", () => {
    for (const raw of [`${"word ".repeat(60)}. End.`, "# Title\n\nText.", "- a\n- b"]) expect(lead(raw)).toEqual(parse(raw));
  });
});

const play = async (raw: string, size = 7) => {
  const bytes = new TextEncoder().encode(raw);
  const stream = new ReadableStream({
    start(c) {
      for (let i = 0; i < bytes.length; i += size) c.enqueue(bytes.slice(i, i + size));
      c.close();
    },
  });
  const state = newAnswer();
  for await (const event of readEvents(stream)) reduce(state, event);
  return state;
};
const sources = `data: ${JSON.stringify({ type: "sources", sources: [{ id: 1 }] })}\n\n`;

describe("reading the answer stream", () => {
  it("joins sources and text that arrive in arbitrary pieces, including split characters", async () => {
    const state = await play(sources + modelStream("Suhu 30 °C – panas [1]."), 3);
    expect(state).toMatchObject({ text: "Suhu 30 °C – panas [1].", sources: [{ id: 1 }], finished: true });
    expect(outcome(state)).toBeNull();
  });

  it("collects steps and tables from the data agent", async () => {
    const events = [{ type: "step", text: "Reading rows" }, { type: "table", rows: [[1]] }, { type: "text", text: "5.8%" }, { type: "done", stop_reason: "stop" }];
    const state = await play(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""));
    expect(state).toMatchObject({ step: "Reading rows", tables: [{ rows: [[1]] }], text: "5.8%" });
    expect(outcome(state)).toBeNull();
  });

  it.each([
    ["a refusal", modelStream("", "content_filter"), "refusal"],
    ["an answer over the length limit", modelStream("Half", "length"), "too_long"],
    ["an empty answer", modelStream(""), "empty"],
    ["a dropped connection", modelStream("Half").split("\n\n").slice(0, 2).join("\n\n"), "cut_off"],
    ["no match", `data: {"type":"done","stop_reason":"no_match"}\n\n`, "no_match"],
    ["our own error event", `data: {"type":"error","error":{"code":"cut_off","message":"m"}}\n\n`, "cut_off"],
    ["the model's error event", `data: {"error":{"type":"server_error","message":"internal"}}\n\n`, "ai_failed"],
  ])("explains %s", async (_name, raw, code) => {
    const result = outcome(await play(raw));
    expect(result?.code).toBe(code);
    expect(result?.message).not.toContain("internal");
  });
});
