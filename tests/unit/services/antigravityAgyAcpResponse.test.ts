import assert from "node:assert/strict";
import test from "node:test";

import { AgyAcpBridgeError } from "../../../open-sse/services/antigravityAgyAcpSupervisor.ts";

const { buildAgyAcpCompletion, mapAgyAcpUsage, streamAgyAcpCompletion } =
  await import("../../../open-sse/services/antigravityAgyAcpResponse.ts");

const meta = { id: "chatcmpl-test", model: "gemini-4-neon-high", created: 1_800_000_000 };

async function* events(list: unknown[]) {
  for (const event of list) yield event as never;
}

async function readSse(stream: ReadableStream<Uint8Array>): Promise<unknown[]> {
  const text = await new Response(stream).text();
  return text
    .split("\n\n")
    .filter(Boolean)
    .map((frame) => frame.replace(/^data: /, ""))
    .map((data) => (data === "[DONE]" ? data : JSON.parse(data)));
}

test("maps ACP usage onto OpenAI usage without double-counting thought tokens", () => {
  // Real agy 1.5.18 receipt shape: thoughtTokens are part of outputTokens.
  assert.deepEqual(
    mapAgyAcpUsage({
      inputTokens: 8,
      outputTokens: 7,
      thoughtTokens: 3,
      cachedReadTokens: 2,
      totalTokens: 17,
    }),
    {
      prompt_tokens: 10,
      completion_tokens: 7,
      total_tokens: 17,
      prompt_tokens_details: { cached_tokens: 2 },
      completion_tokens_details: { reasoning_tokens: 3 },
    }
  );
  assert.equal(mapAgyAcpUsage(null), undefined);
});

test("reports the largest call's context as the prompt and keeps agy's sums aside", () => {
  const summed = {
    inputTokens: 30_000,
    cachedReadTokens: 90_000,
    outputTokens: 7,
    thoughtTokens: 3,
    totalTokens: 120_007,
  };
  assert.deepEqual(mapAgyAcpUsage(summed, 50_000), {
    prompt_tokens: 50_000,
    completion_tokens: 7,
    total_tokens: 50_007,
    prompt_tokens_details: { cached_tokens: 37_500 },
    completion_tokens_details: { reasoning_tokens: 3 },
    agy_cumulative_usage: {
      prompt_tokens: 120_000,
      cached_tokens: 90_000,
      completion_tokens: 7,
      total_tokens: 120_007,
    },
  });
  // No context reported, or a context no smaller than the sums (one call): agy's figures as is.
  for (const context of [undefined, 0, 120_000, 200_000]) {
    assert.equal(mapAgyAcpUsage(summed, context)?.prompt_tokens, 120_000);
    assert.equal(mapAgyAcpUsage(summed, context)?.agy_cumulative_usage, undefined);
  }
});

test("builds a non-streaming completion with text and reasoning", async () => {
  const completion = await buildAgyAcpCompletion(
    events([
      { type: "reasoning", text: "think" },
      { type: "text", text: "Hel" },
      { type: "text", text: "lo" },
      { type: "done", stopReason: "end_turn", usage: { inputTokens: 1, outputTokens: 2 } },
    ]),
    meta
  );
  assert.deepEqual(completion, {
    id: "chatcmpl-test",
    object: "chat.completion",
    created: 1_800_000_000,
    model: "gemini-4-neon-high",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content: "Hello", reasoning_content: "think" },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
  });
});

test("builds a tool-call completion that pauses the ACP turn", async () => {
  const toolCalls = [
    { id: "call_1", type: "function", function: { name: "a", arguments: "{}" } },
    { id: "call_2", type: "function", function: { name: "b", arguments: '{"x":1}' } },
  ];
  const completion = await buildAgyAcpCompletion(events([{ type: "tool_calls", toolCalls }]), meta);
  assert.deepEqual(completion.choices[0], {
    index: 0,
    message: { role: "assistant", content: null, tool_calls: toolCalls },
    finish_reason: "tool_calls",
  });
});

test("maps ACP stop reasons to OpenAI finish reasons", async () => {
  for (const [stopReason, finish] of [
    ["end_turn", "stop"],
    ["max_tokens", "length"],
    ["max_turn_requests", "length"],
    ["refusal", "content_filter"],
  ]) {
    const completion = await buildAgyAcpCompletion(
      events([{ type: "done", stopReason, usage: null }]),
      meta
    );
    assert.equal(completion.choices[0].finish_reason, finish);
  }
});

test("throws the typed bridge error for a failed non-streaming turn", async () => {
  await assert.rejects(
    buildAgyAcpCompletion(
      events([
        { type: "text", text: "partial" },
        { type: "error", error: new AgyAcpBridgeError("lost", "agy_acp_continuation_lost", 409) },
      ]),
      meta
    ),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError && error.code === "agy_acp_continuation_lost"
  );
});

test("streams OpenAI chunks with role, deltas, finish reason, usage and DONE", async () => {
  const frames = await readSse(
    streamAgyAcpCompletion(
      events([
        { type: "reasoning", text: "think" },
        { type: "text", text: "Hi" },
        { type: "done", stopReason: "end_turn", usage: { inputTokens: 1, outputTokens: 1 } },
      ]),
      meta
    )
  );
  const deltas = frames.slice(0, -1).map((frame) => (frame as { choices: unknown[] }).choices[0]);
  assert.deepEqual(deltas, [
    { index: 0, delta: { role: "assistant" }, finish_reason: null },
    { index: 0, delta: { reasoning_content: "think" }, finish_reason: null },
    { index: 0, delta: { content: "Hi" }, finish_reason: null },
    { index: 0, delta: {}, finish_reason: "stop" },
  ]);
  const final = frames.at(-2) as { usage: unknown; object: string };
  assert.equal(final.object, "chat.completion.chunk");
  assert.deepEqual(final.usage, { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 });
  assert.equal(frames.at(-1), "[DONE]");
});

test("streams parallel tool calls with indexes and a tool_calls finish reason", async () => {
  const frames = await readSse(
    streamAgyAcpCompletion(
      events([
        {
          type: "tool_calls",
          toolCalls: [
            { id: "call_1", type: "function", function: { name: "a", arguments: "{}" } },
            { id: "call_2", type: "function", function: { name: "b", arguments: "{}" } },
          ],
        },
      ]),
      meta
    )
  );
  const choices = frames.slice(0, -1).map((frame) => (frame as { choices: unknown[] }).choices[0]);
  assert.deepEqual(choices[1], {
    index: 0,
    delta: {
      tool_calls: [
        { index: 0, id: "call_1", type: "function", function: { name: "a", arguments: "{}" } },
        { index: 1, id: "call_2", type: "function", function: { name: "b", arguments: "{}" } },
      ],
    },
    finish_reason: null,
  });
  assert.deepEqual(choices.at(-1), { index: 0, delta: {}, finish_reason: "tool_calls" });
});

test("ends a failed stream with a sanitized error frame and no DONE", async () => {
  const frames = await readSse(
    streamAgyAcpCompletion(
      events([
        { type: "text", text: "partial" },
        { type: "error", error: new AgyAcpBridgeError("timed out", "agy_acp_tool_timeout", 504) },
      ]),
      meta
    )
  );
  assert.deepEqual(frames.at(-1), {
    error: { message: "timed out", type: "agy_acp_error", code: "agy_acp_tool_timeout" },
  });
  assert.ok(!frames.includes("[DONE]"));
});

test("notifies the owner when cancelled before any turn event was consumed", async () => {
  let cancelled = 0;
  const reader = streamAgyAcpCompletion(events([{ type: "text", text: "x" }]), meta, {
    onCancel: () => (cancelled += 1),
  }).getReader();
  await reader.read();
  await reader.cancel();
  assert.equal(cancelled, 1);
});

test("stops consuming turn events when the stream consumer cancels", async () => {
  let finalized = false;
  async function* endless() {
    try {
      while (true) {
        yield { type: "text", text: "x" } as never;
        await new Promise((resolve) => setTimeout(resolve, 1));
      }
    } finally {
      finalized = true;
    }
  }
  let cancelled = 0;
  const stream = streamAgyAcpCompletion(endless(), meta, { onCancel: () => (cancelled += 1) });
  const reader = stream.getReader();
  await reader.read();
  await reader.read();
  await reader.cancel();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(finalized, true);
  assert.equal(cancelled, 1);
});

test("folds agy's separately reported cached tokens into OpenAI prompt_tokens", () => {
  // Live agy 1.5.18 receipt: total = input + cachedRead + output (input excludes cache).
  assert.deepEqual(
    mapAgyAcpUsage({
      inputTokens: 13731,
      outputTokens: 115,
      cachedReadTokens: 9450,
      cachedWriteTokens: 0,
      thoughtTokens: 0,
      totalTokens: 23296,
    }),
    {
      prompt_tokens: 23181,
      completion_tokens: 115,
      total_tokens: 23296,
      prompt_tokens_details: { cached_tokens: 9450 },
    }
  );
});
