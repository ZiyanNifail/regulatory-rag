import { describe, expect, it } from "vitest";
import { FILES, fileOf, stamps } from "../public/files.js";

describe("topic files", () => {
  it("recognise their own questions", () => {
    for (const file of FILES) for (const question of file.questions) expect(fileOf(question)?.name, question).toBe(file.name);
  });

  it("go by the topic a question names first, or by none", () => {
    expect(fileOf("Do AI rules mention privacy?")?.name).toBe("Artificial intelligence");
    expect(fileOf("What must airlines maintain?")).toBeUndefined();
  });
});

describe("stamps", () => {
  const on = (source: object) => stamps(source as any, "2026-12-24").map((s) => `${s.tone}: ${s.text} ${s.day}`);

  it("tell open comment periods from closed ones, and count the last day as open", () => {
    expect(on({ comments_close_on: "2027-01-19" })).toEqual(["act: Comment by 2027-01-19"]);
    expect(on({ comments_close_on: "2026-12-24" })).toEqual(["act: Comment by 2026-12-24"]);
    expect(on({ comments_close_on: "2026-12-23" })).toEqual(["past: Comments closed 2026-12-23"]);
  });

  it("say from when a rule is in force", () => {
    expect(on({ effective_on: "2027-01-01" })).toEqual(["law: In force from 2027-01-01"]);
    expect(on({ effective_on: "2026-12-24" })).toEqual(["law: In force since 2026-12-24"]);
    expect(on({})).toEqual([]);
  });
});
