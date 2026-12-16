import { logger } from "../utils/logger.ts";

import type { AgyAcpTurnEvent } from "./antigravityAgyAcpTurn.ts";
import type { AgyAcpOpenAiToolCall } from "./antigravityAgyAcpTools.ts";

type JsonRecord = Record<string, unknown>;

const log = logger("AGY_ACP");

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
  /** agy's own totals, summed over every internal model call of the prompt. */
  agy_cumulative_usage?: {
    prompt_tokens: number;
    cached_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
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
  usage: JsonRecord | null | undefined,
  contextTokens?: number
): AgyAcpOpenAiUsage | undefined {
  if (!usage) return undefined;
  // agy reports cache reads/writes beside inputTokens (total = input + cached + output);
  // OpenAI's prompt_tokens includes cached tokens, with cached_tokens as a breakdown.
  const summedCached = count(usage.cachedReadTokens);
  const summedPrompt = count(usage.inputTokens) + summedCached + count(usage.cachedWriteTokens);
  const reasoning = count(usage.thoughtTokens);
  const completion = count(usage.outputTokens);
  const summedTotal = count(usage.totalTokens) || summedPrompt + completion;
  // These are sums over every model call agy made for the prompt (one per internal step), so a
  // long tool loop reports a multiple of its real context (1.48M for 548K, 2026-12-16). The
  // prompt is the context of the largest call when agy reported it (usage_update), with the
  // summed cache share applied to it.
  const context = count(contextTokens);
  if (!context || !summedPrompt || context >= summedPrompt) {
    return {
      prompt_tokens: summedPrompt,
      completion_tokens: completion,
      total_tokens: summedTotal,
      ...(summedCached ? { prompt_tokens_details: { cached_tokens: summedCached } } : {}),
      ...(reasoning ? { completion_tokens_details: { reasoning_tokens: reasoning } } : {}),
    };
  }
  const cached = Math.round((context * summedCached) / summedPrompt);
  // The response sanitizer drops unknown usage fields, so agy's sums are also logged.
  log.info("agy usage: prompt reported as the largest call's context", {
    contextTokens: context,
    summedPromptTokens: summedPrompt,
    summedCachedTokens: summedCached,
    completionTokens: completion,
    summedTotalTokens: summedTotal,
  });
  return {
    prompt_tokens: context,
    completion_tokens: completion,
    total_tokens: context + completion,
    ...(cached ? { prompt_tokens_details: { cached_tokens: cached } } : {}),
    ...(reasoning ? { completion_tokens_details: { reasoning_tokens: reasoning } } : {}),
    agy_cumulative_usage: {
      prompt_tokens: summedPrompt,
      cached_tokens: summedCached,
      completion_tokens: completion,
      total_tokens: summedTotal,
    },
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
      usage = mapAgyAcpUsage(event.usage, event.contextTokens);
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
          frame(
            chunk(
              {},
              finishReason(event.stopReason),
              mapAgyAcpUsage(event.usage, event.contextTokens)
            )
          )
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
