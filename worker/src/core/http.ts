// Shared file: identical in all five RAG repos.

/** A failure with a message that is safe to show a visitor. Details go to the log, not the response. */
export class AppError extends Error {
  constructor(readonly status: number, readonly code: string, message: string, readonly retryAt?: string) {
    super(message);
  }
}

export function errorResponse(error: unknown): Response {
  if (!(error instanceof AppError)) {
    console.error("unexpected error", error);
    error = new AppError(500, "internal", "Something went wrong on our side. Try again in a moment.");
  }
  const { status, code, message, retryAt } = error as AppError;
  return Response.json({ error: { code, message, retry_at: retryAt } }, { status, headers: { "cache-control": "no-store" } });
}

const encoder = new TextEncoder();
export const sseBytes = (event: object): Uint8Array => encoder.encode(`data: ${JSON.stringify(event)}\n\n`);

export const SSE_HEADERS = {
  "content-type": "text/event-stream; charset=utf-8",
  "cache-control": "no-store",
  "x-content-type-options": "nosniff",
};

export const eventStream = (...events: object[]): Response =>
  new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""), { headers: SSE_HEADERS });
