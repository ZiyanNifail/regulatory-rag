// Shared file: identical in all five RAG repos.
import { AppError } from "./http";
import type { Env } from "./types";

/** Tried in order. The first writes the better-cited answers; the second is there for when it is slow or down.
 *  Reasoning is off or low: it made answers five times slower and no better at sticking to the sources. */
const MODELS = [
  { id: "@cf/google/gemma-4-26b-a4b-it", settings: { chat_template_kwargs: { enable_thinking: false } } },
  { id: "@cf/openai/gpt-oss-20b", settings: { reasoning_effort: "low" } },
];
const MAX_TOKENS = 2_000;
const FIRST_WORD_MS = 15_000;

export interface ToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}
export interface AssistantMessage {
  role: "assistant";
  content: string;
  tool_calls?: ToolCall[];
}
export type Message =
  | { role: "system" | "user"; content: string }
  | AssistantMessage
  | { role: "tool"; tool_call_id: string; content: string };
export interface Tool {
  type: "function";
  function: { name: string; description: string; parameters: object };
}
export interface ChatInput {
  messages: Message[];
  tools?: Tool[];
  tool_choice?: "auto" | "none";
  max_completion_tokens?: number;
}
export interface Reply {
  message: AssistantMessage;
  finish: "stop" | "length" | "tool_calls" | "content_filter";
}

export function aiError(error: unknown): AppError {
  if (error instanceof AppError) return error;
  const text = String(error);
  if (/\b4006\b|daily free allocation/i.test(text)) {
    return new AppError(503, "quota", "This demo has used its free AI allowance for today. It resets at midnight UTC.");
  }
  if (/\b(3040|3036|429)\b|capacity|TimeoutError/i.test(text)) {
    return new AppError(503, "ai_busy", "The AI service is busy. Wait a few seconds and ask again.");
  }
  return new AppError(502, "ai_failed", "The AI service failed to answer. Try again in a moment.");
}

async function firstToReply<T>(env: Env, input: object, wait: number, read: (output: unknown, signal: AbortSignal) => Promise<T>): Promise<T> {
  let failure = new AppError(502, "ai_failed", "");
  for (const { id, settings } of MODELS) {
    const control = new AbortController();
    let timer: ReturnType<typeof setTimeout> | null = null;
    const late = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        reject(new DOMException(`no reply in ${wait} ms`, "TimeoutError"));
        control.abort();
      }, wait);
    });
    try {
      const reply = env.AI.run(id as keyof AiModels, { temperature: 0.2, max_completion_tokens: MAX_TOKENS, ...input, ...settings } as never, { signal: control.signal });
      return await Promise.race([late, reply.then((output) => read(output, control.signal))]);
    } catch (error) {
      console.error(`${id} failed`, String(error));
      failure = aiError(error);
      if (failure.code === "quota") break; // both models draw on the same allowance
    } finally {
      clearTimeout(timer);
    }
  }
  throw failure;
}

/** Starts an answer. Returns its first bytes and the rest of the model's raw event stream. The page reads
 *  the events, so the Worker spends no processor time on them: the free plan allows 10 ms a request. */
export function streamAnswer(env: Env, system: string, user: string): Promise<{ first: Uint8Array; rest: ReadableStream<Uint8Array> }> {
  const messages: Message[] = [{ role: "system", content: system }, { role: "user", content: user }];
  return firstToReply(env, { messages, stream: true }, FIRST_WORD_MS, async (output, signal) => {
    if (!(output instanceof ReadableStream)) throw new Error("expected a stream");
    const reader = output.getReader();
    signal.addEventListener("abort", () => void reader.cancel().catch(() => {}));
    const { value } = await reader.read();
    if (!value) throw new Error("empty stream");
    reader.releaseLock();
    return { first: value as Uint8Array, rest: output as ReadableStream<Uint8Array> };
  });
}

/** One complete reply, for tool use and small side jobs. `timeout` covers both models together. */
export function chat(env: Env, input: ChatInput, timeout = 40_000): Promise<Reply> {
  return firstToReply(env, input, timeout / 2, async (output) => {
    const choice = (output as { choices?: { message?: Partial<AssistantMessage>; finish_reason?: Reply["finish"] }[] }).choices?.[0];
    if (!choice?.message) throw new Error("reply without a message");
    const { content, tool_calls } = choice.message;
    return {
      message: { role: "assistant", content: content ?? "", ...(tool_calls?.length ? { tool_calls } : {}) },
      finish: choice.finish_reason ?? "stop",
    };
  });
}
