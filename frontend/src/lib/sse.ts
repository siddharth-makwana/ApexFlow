// Streaming chat over Server-Sent Events using fetch + ReadableStream.
// EventSource is not used: it cannot POST a body and cannot be aborted with an AbortController.

export type StreamEvent =
  | { event: "tool_call"; data: { tool?: string; params?: unknown; status?: string } }
  | { event: "sources"; data: { sources: unknown[]; search_query?: string; rewritten?: boolean } }
  | { event: "token"; data: { text: string } }
  | { event: "done"; data: { final_text: string; metadata: Record<string, unknown> } }
  | { event: "error"; data: { message: string } };

/** Incremental SSE parser: feed it arbitrary text chunks, get complete events back. */
export class SseParser {
  private buffer = "";

  feed(chunk: string): Array<{ event: string; data: string }> {
    this.buffer += chunk.replace(/\r\n/g, "\n");
    const out: Array<{ event: string; data: string }> = [];
    let boundary = this.buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = this.buffer.slice(0, boundary);
      this.buffer = this.buffer.slice(boundary + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith(":")) continue; // comment / keep-alive
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length) out.push({ event, data: data.join("\n") });
      boundary = this.buffer.indexOf("\n\n");
    }
    return out;
  }
}

export interface StreamChatInput {
  query: string;
  strategy: string;
  sessionId?: string;
  model?: string;
  privateMode?: boolean;
  userId?: string;
}

export class StreamUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StreamUnavailableError";
  }
}

/**
 * Opens the stream and calls onEvent for each typed event.
 * Resolves when the stream ends. Rejects with AbortError when `signal` aborts, with
 * StreamUnavailableError if nothing was received (caller may fall back to REST).
 */
export async function streamChat(
  input: StreamChatInput,
  onEvent: (e: StreamEvent) => void,
  signal: AbortSignal,
  baseUrl = "",
  token?: string,
): Promise<void> {
  let response: Response;
  // Loaded on demand: keeps this module importable by the plain-node test runner.
  const { authFetch } = await import("./auth");
  try {
    response = await authFetch(`${baseUrl}/api/chat/stream`, {
      method: "POST",
      signal,
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        "X-Request-ID": crypto.randomUUID(),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({
        query: input.query,
        strategy: input.strategy,
        session_id: input.sessionId,
        model: input.model,
        private: input.privateMode ?? false,
        user_id: input.userId,
      }),
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new StreamUnavailableError("RAG API is unreachable.");
  }

  if (!response.ok || !response.body) {
    let message = `Streaming failed (${response.status})`;
    try {
      const body = await response.json();
      if (body?.error) message = body.error;
    } catch {
      /* not JSON */
    }
    // 4xx is the user's problem (bad model, private+cloud...): do not silently retry via REST.
    if (response.status >= 400 && response.status < 500) throw new Error(message);
    throw new StreamUnavailableError(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      for (const frame of parser.feed(decoder.decode(value, { stream: true }))) {
        try {
          onEvent({ event: frame.event, data: JSON.parse(frame.data) } as StreamEvent);
        } catch (error) {
          if (error instanceof SyntaxError) continue; // ignore a malformed frame
          throw error;
        }
      }
    }
  } finally {
    // Aborting the fetch cancels the reader, which closes the connection; the server notices
    // on its next write and closes the model's HTTP stream.
    reader.cancel().catch(() => undefined);
  }
}
