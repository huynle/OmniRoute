import assert from "node:assert/strict";
import test from "node:test";

import { AgyAcpBridgeError } from "../../../open-sse/services/antigravityAgyAcpSupervisor.ts";
import type {
  AgyAcpBrokerBinding,
  AgyAcpBrokerTurn,
} from "../../../open-sse/services/antigravityAgyAcpBroker.ts";

const { AgyAcpTurn } = await import("../../../open-sse/services/antigravityAgyAcpTurn.ts");

type JsonRecord = Record<string, unknown>;
type PromptOptions = {
  signal?: AbortSignal | null;
  onUpdate?: (update: JsonRecord) => void;
  onPermission?: (toolCall: { rawInput?: unknown }) => boolean | Promise<boolean>;
};
type Script = (ctx: {
  options: PromptOptions;
  broker: () => AgyAcpBrokerTurn;
  text: (text: string) => void;
  thought: (text: string) => void;
}) => Promise<{ stopReason: string; usage: JsonRecord | null }>;

const weatherTool = {
  type: "function",
  function: {
    name: "get_weather",
    parameters: {
      type: "object",
      properties: { city: { type: "string" } },
      required: ["city"],
      additionalProperties: false,
    },
  },
};
const calendarTool = {
  type: "function",
  function: {
    name: "get_calendar",
    parameters: {
      type: "object",
      properties: { date: { type: "string" } },
      required: ["date"],
      additionalProperties: false,
    },
  },
};

function harness(script: Script, extra: Partial<Record<string, unknown>> = {}) {
  let brokerTurn: AgyAcpBrokerTurn | null = null;
  let cleared = 0;
  const binding: AgyAcpBrokerBinding = {
    mcpServer: {},
    setCatalog: () => {},
    setTurn: (turn) => {
      brokerTurn = turn;
    },
    clearTurn: () => {
      brokerTurn = null;
      cleared += 1;
    },
    revoke: () => {},
  };
  const supervisor = {
    generation: 1,
    prompt: (_sessionId: string, _prompt: JsonRecord[], options: PromptOptions) =>
      script({
        options,
        broker: () => {
          assert.ok(brokerTurn, "broker turn must be installed");
          return brokerTurn;
        },
        text: (text) =>
          options.onUpdate?.({
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text },
          }),
        thought: (text) =>
          options.onUpdate?.({
            sessionUpdate: "agent_thought_chunk",
            content: { type: "text", text },
          }),
      }),
  };
  let id = 0;
  const turn = new AgyAcpTurn({
    supervisor,
    binding,
    sessionId: "s-1",
    prompt: [{ type: "text", text: "hi" }],
    tools: [weatherTool, calendarTool],
    parallelToolCalls: true,
    toolChoice: "auto",
    idFactory: () => `call_${++id}`,
    toolTimeoutMs: 2_000,
    ...extra,
  });
  return { turn, supervisor, cleared: () => cleared };
}

async function collect(turn: InstanceType<typeof AgyAcpTurn>, signal?: AbortSignal) {
  const events: JsonRecord[] = [];
  for await (const event of turn.nextLeg(signal)) events.push(event as JsonRecord);
  return events;
}

test("streams text and reasoning then finishes a tool-free turn", async () => {
  const { turn, cleared } = harness(async ({ text, thought }) => {
    thought("plan");
    text("Hello");
    text(" world");
    return { stopReason: "end_turn", usage: { inputTokens: 3, outputTokens: 2 } };
  });
  turn.start();
  assert.deepEqual(await collect(turn), [
    { type: "reasoning", text: "plan" },
    { type: "text", text: "Hello" },
    { type: "text", text: " world" },
    { type: "done", stopReason: "end_turn", usage: { inputTokens: 3, outputTokens: 2 } },
  ]);
  assert.equal(turn.state, "done");
  assert.equal(cleared(), 1);
});

test("suspends on a batch, resumes with out-of-order results, and continues the same turn", async () => {
  let toolReply: unknown = null;
  const { turn } = harness(async ({ options, broker, text }) => {
    text("Checking.");
    const rawInput = {
      calls: [
        { name: "get_weather", arguments: { city: "Austin" } },
        { name: "get_calendar", arguments: { date: "2026-11-28" } },
      ],
    };
    assert.equal(await options.onPermission?.({ rawInput }), true);
    const reply = await broker().onCall("submit_tool_batch", rawInput);
    toolReply = reply;
    text("Sunny, no meetings.");
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();

  const first = await collect(turn);
  assert.deepEqual(first, [
    { type: "text", text: "Checking." },
    {
      type: "tool_calls",
      toolCalls: [
        {
          id: "call_1",
          type: "function",
          function: { name: "get_weather", arguments: '{"city":"Austin"}' },
        },
        {
          id: "call_2",
          type: "function",
          function: { name: "get_calendar", arguments: '{"date":"2026-11-28"}' },
        },
      ],
    },
  ]);
  assert.equal(turn.state, "awaiting_tools");
  assert.deepEqual(turn.pendingToolCallIds, ["call_1", "call_2"]);

  turn.submitToolResults([
    { toolCallId: "call_2", content: "no meetings" },
    { toolCallId: "call_1", content: "sunny" },
  ]);
  const second = await collect(turn);
  assert.deepEqual(second, [
    { type: "text", text: "Sunny, no meetings." },
    { type: "done", stopReason: "end_turn", usage: null },
  ]);
  assert.equal((toolReply as { isError: boolean }).isError, false);
  assert.deepEqual(JSON.parse((toolReply as { text: string }).text), {
    results: [
      { name: "get_weather", content: "sunny" },
      { name: "get_calendar", content: "no meetings" },
    ],
  });
});

test("denies permission for tool calls that are not a valid broker batch", async () => {
  const { turn } = harness(async ({ options }) => {
    assert.equal(await options.onPermission?.({ rawInput: { command: "rm -rf /" } }), false);
    assert.equal(
      await options.onPermission?.({
        rawInput: { calls: [{ name: "get_weather", arguments: { town: "x" } }] },
      }),
      false
    );
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  await collect(turn);
});

test("returns an MCP error for an invalid batch so the model can retry, then fails after repeated misuse", async () => {
  const replies: unknown[] = [];
  const { turn } = harness(
    async ({ broker }) => {
      for (let attempt = 0; attempt < 3; attempt += 1) {
        replies.push(await broker().onCall("submit_tool_batch", { calls: [{ name: "nope" }] }));
      }
      return { stopReason: "end_turn", usage: null };
    },
    { maxInvalidBatches: 2 }
  );
  turn.start();
  const events = await collect(turn);
  assert.equal((replies[0] as { isError: boolean }).isError, true);
  const last = events.at(-1) as { type: string; error: AgyAcpBridgeError };
  assert.equal(last.type, "error");
  assert.equal(last.error.code, "agy_acp_invalid_tool_batch");
  assert.equal(turn.state, "failed");
});

test("rejects tool results for unknown call IDs without resuming", async () => {
  const { turn } = harness(async ({ broker }) => {
    await broker().onCall("submit_tool_batch", {
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    });
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  await collect(turn);
  assert.throws(
    () => turn.submitToolResults([{ toolCallId: "call_999", content: "x" }]),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError && error.code === "agy_acp_invalid_tool_result"
  );
  assert.equal(turn.state, "awaiting_tools");
});

test("requires every pending result before resuming", async () => {
  const { turn } = harness(async ({ broker }) => {
    await broker().onCall("submit_tool_batch", {
      calls: [
        { name: "get_weather", arguments: { city: "Austin" } },
        { name: "get_calendar", arguments: { date: "d" } },
      ],
    });
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  await collect(turn);
  assert.throws(
    () => turn.submitToolResults([{ toolCallId: "call_1", content: "x" }]),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError && error.code === "agy_acp_missing_tool_results"
  );
});

test("fails closed with continuation-lost when the process generation changes while paused", async () => {
  const { turn, supervisor } = harness(async ({ broker }) => {
    await broker().onCall("submit_tool_batch", {
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    });
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  await collect(turn);
  supervisor.generation = 2;
  assert.throws(
    () => turn.submitToolResults([{ toolCallId: "call_1", content: "sunny" }]),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError && error.code === "agy_acp_continuation_lost"
  );
  assert.equal(turn.state, "failed");
});

test("fails closed when the ACP prompt dies while waiting for client tools", async () => {
  let crash: (error: Error) => void = () => {};
  const { turn } = harness(
    ({ broker }) =>
      new Promise((_, reject) => {
        crash = reject;
        void broker().onCall("submit_tool_batch", {
          calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
        });
      })
  );
  turn.start();
  await collect(turn);
  crash(new AgyAcpBridgeError("exited", "agy_acp_process_exited", 502));
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(turn.state, "failed");
  assert.throws(
    () => turn.submitToolResults([{ toolCallId: "call_1", content: "sunny" }]),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError && error.code === "agy_acp_continuation_lost"
  );
});

test("cancels the ACP prompt when the client aborts a running leg", async () => {
  let promptSignal: AbortSignal | null | undefined;
  const { turn } = harness(
    ({ options }) =>
      new Promise((_, reject) => {
        promptSignal = options.signal;
        options.signal?.addEventListener("abort", () =>
          reject(new AgyAcpBridgeError("cancelled", "agy_acp_cancelled", 499))
        );
      })
  );
  turn.start();
  const controller = new AbortController();
  const pending = collect(turn, controller.signal);
  controller.abort();
  const events = await pending;
  assert.equal(promptSignal?.aborted, true);
  assert.equal((events.at(-1) as { error: AgyAcpBridgeError }).error.code, "agy_acp_cancelled");
  assert.equal(turn.state, "failed");
});

test("expires an abandoned tool continuation and cancels the turn", async () => {
  let promptSignal: AbortSignal | null | undefined;
  const { turn } = harness(
    async ({ options, broker }) => {
      promptSignal = options.signal;
      const reply = await broker().onCall("submit_tool_batch", {
        calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
      });
      assert.equal(reply.isError, true);
      return { stopReason: "cancelled", usage: null };
    },
    { toolTimeoutMs: 20 }
  );
  turn.start();
  await collect(turn);
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.equal(turn.state, "failed");
  assert.equal(promptSignal?.aborted, true);
  assert.throws(
    () => turn.submitToolResults([{ toolCallId: "call_1", content: "late" }]),
    (error: unknown) => error instanceof AgyAcpBridgeError && error.code === "agy_acp_tool_timeout"
  );
});

test("exposes no broker tools when tool choice is none", async () => {
  const { turn } = harness(async () => ({ stopReason: "end_turn", usage: null }), {
    toolChoice: "none",
  });
  assert.deepEqual(turn.exposedTools, []);
});

test("exposes exactly the generated batch tool for the session catalog", () => {
  const { turn } = harness(async () => ({ stopReason: "end_turn", usage: null }));
  assert.deepEqual(
    turn.exposedTools.map((tool) => tool.name),
    ["submit_tool_batch"]
  );
});

test("releases the leg when a consumer stops right after a terminal event", async () => {
  const { turn } = harness(async ({ broker }) => {
    await broker().onCall("submit_tool_batch", {
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    });
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  const leg = turn.nextLeg();
  const first = await leg.next();
  assert.equal((first.value as { type: string }).type, "tool_calls");
  // Deliberately never call leg.next()/return(): the next leg must still be allowed.
  turn.submitToolResults([{ toolCallId: "call_1", content: "sunny" }]);
  const second = await collect(turn);
  assert.equal((second.at(-1) as { type: string }).type, "done");
});
