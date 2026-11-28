import type { AgyAcpTurnEvent } from "./antigravityAgyAcpTurn.ts";
import type { AgyAcpOpenAiToolCall } from "./antigravityAgyAcpTools.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpCompletionMeta = {
  id: string;
  model: string;
  created: number;
};

export type AgyAcpOpenAiUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prompt_tokens_details?: { cached_tokens: number };
  completion_tokens_details?: { reasoning_tokens: number };
};

type FinishReason = "stop" | "length" | "content_filter" | "tool_calls";

function count(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
}

/**
 * agy's `outputTokens` already include `thoughtTokens` (live agy 1.5.18:
 * total = input + output, with thought tokens inside output), matching OpenAI,
 * where reasoning_tokens is a breakdown of completion_tokens, not an addend.
 */
export function mapAgyAcpUsage(
  usage: JsonRecord | null | undefined
): AgyAcpOpenAiUsage | undefined {
  if (!usage) return undefined;
  // agy reports cache reads/writes beside inputTokens (total = input + cached + output);
  // OpenAI's prompt_tokens includes cached tokens, with cached_tokens as a breakdown.
  const cached = count(usage.cachedReadTokens);
  const prompt = count(usage.inputTokens) + cached + count(usage.cachedWriteTokens);
  const reasoning = count(usage.thoughtTokens);
  const completion = count(usage.outputTokens);
  const total = count(usage.totalTokens) || prompt + completion;
  return {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: total,
    ...(cached ? { prompt_tokens_details: { cached_tokens: cached } } : {}),
    ...(reasoning ? { completion_tokens_details: { reasoning_tokens: reasoning } } : {}),
  };
}

function finishReason(stopReason: string): FinishReason {
  if (stopReason === "max_tokens" || stopReason === "max_turn_requests") return "length";
  if (stopReason === "refusal") return "content_filter";
  return "stop";
}

/** Collect one turn leg into an OpenAI `chat.completion`; throws the typed bridge error on failure. */
export async function buildAgyAcpCompletion(
  events: AsyncIterable<AgyAcpTurnEvent>,
  meta: AgyAcpCompletionMeta
) {
  let content = "";
  let reasoning = "";
  let toolCalls: AgyAcpOpenAiToolCall[] | null = null;
  let finish: FinishReason = "stop";
  let usage: AgyAcpOpenAiUsage | undefined;
  for await (const event of events) {
    if (event.type === "text") content += event.text;
    else if (event.type === "reasoning") reasoning += event.text;
    else if (event.type === "tool_calls") {
      toolCalls = event.toolCalls;
      finish = "tool_calls";
    } else if (event.type === "done") {
      finish = finishReason(event.stopReason);
      usage = mapAgyAcpUsage(event.usage);
    } else if (event.type === "error") {
      throw event.error;
    }
  }
  const message: JsonRecord = {
    role: "assistant",
    content: content || (toolCalls ? null : ""),
  };
  if (reasoning) message.reasoning_content = reasoning;
  if (toolCalls) message.tool_calls = toolCalls;
  return {
    id: meta.id,
    object: "chat.completion" as const,
    created: meta.created,
    model: meta.model,
    choices: [{ index: 0, message, finish_reason: finish }],
    ...(usage ? { usage } : {}),
  };
}

/** Stream one turn leg as OpenAI `chat.completion.chunk` SSE frames. */
export function streamAgyAcpCompletion(
  events: AsyncIterable<AgyAcpTurnEvent>,
  meta: AgyAcpCompletionMeta,
  options: { onCancel?: () => void } = {}
): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  const iterator = events[Symbol.asyncIterator]();
  const frame = (data: unknown) => encoder.encode(`data: ${JSON.stringify(data)}\n\n`);
  const chunk = (delta: JsonRecord, finish: FinishReason | null, usage?: AgyAcpOpenAiUsage) => ({
    id: meta.id,
    object: "chat.completion.chunk",
    created: meta.created,
    model: meta.model,
    choices: [{ index: 0, delta, finish_reason: finish }],
    ...(usage ? { usage } : {}),
  });
  let started = false;

  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (!started) {
        started = true;
        controller.enqueue(frame(chunk({ role: "assistant" }, null)));
        return;
      }
      const next = await iterator.next();
      if (next.done) {
        controller.close();
        return;
      }
      const event = next.value;
      if (event.type !== "text" && event.type !== "reasoning") {
        // Terminal event: finish the source so its cleanup runs now.
        void iterator.return?.();
      }
      if (event.type === "text") {
        controller.enqueue(frame(chunk({ content: event.text }, null)));
      } else if (event.type === "reasoning") {
        controller.enqueue(frame(chunk({ reasoning_content: event.text }, null)));
      } else if (event.type === "tool_calls") {
        controller.enqueue(
          frame(
            chunk(
              {
                tool_calls: event.toolCalls.map((call, index) => ({ index, ...call })),
              },
              null
            )
          )
        );
        controller.enqueue(frame(chunk({}, "tool_calls")));
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        controller.close();
      } else if (event.type === "done") {
        controller.enqueue(
          frame(chunk({}, finishReason(event.stopReason), mapAgyAcpUsage(event.usage)))
        );
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        controller.close();
      } else if (event.type === "error") {
        // Bridge error messages are fixed local strings, never upstream text or stacks.
        controller.enqueue(
          frame({
            error: { message: event.error.message, type: "agy_acp_error", code: event.error.code },
          })
        );
        controller.close();
      }
    },
    async cancel() {
      // Always notify the owner: the event generator may not have started yet,
      // in which case returning it runs none of its cleanup.
      options.onCancel?.();
      await iterator.return?.();
    },
  });
}
