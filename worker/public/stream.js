// Reads the answer stream. Shared file: identical in all five RAG repos.
// The Worker sends its own events first, then the model's stream as it arrives.

export async function* readEvents(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += value ?? "";
    const lines = buffer.split(/\r?\n/);
    buffer = done ? "" : lines.pop();
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      try {
        yield JSON.parse(line.slice(5));
      } catch {
        // A line cut short by a dropped connection. outcome() reports the missing ending.
      }
    }
    if (done) return;
  }
}

export const newAnswer = () => ({ text: "", sources: null, tables: [], step: "", stop: null, finished: false, error: null });

export function reduce(state, event) {
  switch (event.type) {
    case "sources": state.sources = event.sources; break;
    case "step": state.step = event.text; break;
    case "table": state.tables.push(event); break;
    case "text": state.text += event.text; break;
    case "done": state.finished = true; state.stop = event.stop_reason; break;
    case "error": state.error = event.error; break;
    default: { // the model's own events
      const choice = event.choices?.[0];
      state.text += choice?.delta?.content ?? "";
      if (choice?.finish_reason) Object.assign(state, { finished: true, stop: choice.finish_reason });
      if (event.error || event.errors) state.error = { code: "ai_failed", message: "The AI service stopped partway through. Ask again to get a full answer." };
    }
  }
  return state;
}

/** What to tell the reader once the stream has ended, or null when the answer is complete. */
export function outcome(state) {
  if (state.error) return state.error;
  if (state.stop === "no_match") return { code: "no_match", message: "Nothing in the index is close enough to this question to answer it." };
  if (state.stop === "content_filter") return { code: "refusal", message: "The AI declined to answer this question. Try wording it differently." };
  if (state.stop === "length") return { code: "too_long", message: "This answer reached the length limit, so it stops early. Ask about a narrower part of it." };
  if (!state.finished) return { code: "cut_off", message: "The connection dropped, so this answer is incomplete. Ask again to get all of it." };
  if (!state.text.trim()) return { code: "empty", message: "The AI returned an empty answer. Ask again." };
  return null;
}
