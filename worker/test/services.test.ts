// Shared file: identical in all five RAG repos.
import { afterEach, describe, expect, it, vi } from "vitest";
import { rpc } from "../src/core/db";
import { embedTexts } from "../src/core/embed";
import { chat } from "../src/core/llm";
import { fakeAi, fakeEnv, route, unit } from "./helpers";

afterEach(() => vi.restoreAllMocks());

describe("rpc", () => {
  it("calls the SQL function with the publishable key", async () => {
    const fetch = route({ "db.test": () => Response.json([{ id: "a" }]) });
    vi.stubGlobal("fetch", fetch);
    expect(await rpc(fakeEnv(), "t_search", { match_count: 2 })).toEqual([{ id: "a" }]);
    const req = fetch.calls[0]!;
    expect(req.url).toBe("https://db.test/rest/v1/rpc/t_search");
    expect(req.headers.get("apikey")).toBe("sb_publishable_test");
    expect(await req.json()).toEqual({ match_count: 2 });
  });

  it("retries a passing fault once", async () => {
    const replies = [new Response("bad gateway", { status: 502 }), Response.json(1)];
    vi.stubGlobal("fetch", route({ "db.test": () => replies.shift()! }));
    expect(await rpc(fakeEnv(), "f", {})).toBe(1);
  });

  it.each([
    [404, { code: "PGRST202" }, "not_ready"],
    [540, {}, "db_asleep"],
    [500, {}, "search_failed"],
    [401, {}, "search_failed"],
  ])("maps HTTP %i", async (status, body, code) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubGlobal("fetch", route({ "db.test": () => new Response(JSON.stringify(body), { status }) }));
    await expect(rpc(fakeEnv(), "f", {})).rejects.toMatchObject({ code });
  });
});

describe("embedTexts", () => {
  const ai = (run: () => Promise<unknown>) => fakeEnv({ AI: { run } });

  it("returns one vector per text and retries once", async () => {
    const run = vi.fn().mockRejectedValueOnce(new Error("busy")).mockResolvedValue({ data: [unit(0)] });
    expect(await embedTexts(ai(run), ["a"])).toEqual([unit(0)]);
    expect(run).toHaveBeenCalledTimes(2);
  });

  it("explains a used-up daily allowance without retrying", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const run = vi.fn().mockRejectedValue(new Error("4006: you have used up your daily free allocation of 10,000 neurons"));
    await expect(embedTexts(ai(run), ["a"])).rejects.toMatchObject({ code: "quota", status: 503 });
    expect(run).toHaveBeenCalledTimes(1);
  });

  it("rejects a reply of the wrong shape", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    await expect(embedTexts(ai(async () => ({ data: [[1, 2]] })), ["a"])).rejects.toMatchObject({ code: "search_failed" });
  });
});

describe("chat", () => {
  const reply = (message: object, finish_reason: string) => ({ choices: [{ message, finish_reason }] });
  const tools = [{ type: "function" as const, function: { name: "f", description: "d", parameters: {} } }];

  it("returns the message with its tool calls", async () => {
    const call = { id: "1", type: "function", function: { name: "f", arguments: "{}" } };
    const ai = fakeAi(() => reply({ role: "assistant", content: null, tool_calls: [call], reasoning_content: "x" }, "tool_calls"));
    expect(await chat(fakeEnv({ AI: ai }), { messages: [{ role: "user", content: "q" }], tools })).toEqual({
      message: { role: "assistant", content: "", tool_calls: [call] }, finish: "tool_calls",
    });
    expect(ai.calls[0]!.input).toMatchObject({ tools, chat_template_kwargs: { enable_thinking: false } });
  });

  it("gives up on both models within the time allowed", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const ai = fakeAi(() => new Promise(() => {}));
    await expect(chat(fakeEnv({ AI: ai }), { messages: [] }, 20)).rejects.toMatchObject({ code: "ai_busy" });
    expect(ai.calls).toHaveLength(2);
  });
});
