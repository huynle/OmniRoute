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
  onPermission?: (toolCall: {
    title?: string;
    kind?: string;
    rawInput?: unknown;
  }) => boolean | Promise<boolean>;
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
    catalogListedAt: () => null,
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
  const { turn } = harness(async ({ options, text }) => {
    assert.equal(await options.onPermission?.({ rawInput: { command: "rm -rf /" } }), false);
    assert.equal(
      await options.onPermission?.({
        rawInput: { calls: [{ name: "get_weather", arguments: { town: "x" } }] },
      }),
      false
    );
    text("I could not run that.");
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  const events = await collect(turn);
  assert.equal(events.at(-1)?.type, "done");
});

function emptyTurnError(events: JsonRecord[]) {
  const last = events.at(-1) as { type: string; error?: AgyAcpBridgeError } | undefined;
  assert.equal(last?.type, "error", JSON.stringify(events));
  assert.ok(last.error instanceof AgyAcpBridgeError);
  return last.error;
}

test("a reasoning-only turn is a retryable bridge error, not a silent completion", async () => {
  const { turn, cleared } = harness(async ({ thought }) => {
    thought("Let me look at the project files.");
    return { stopReason: "end_turn", usage: { inputTokens: 9, outputTokens: 5 } };
  });
  turn.start();
  const events = await collect(turn);
  assert.deepEqual(events[0], { type: "reasoning", text: "Let me look at the project files." });
  const error = emptyTurnError(events);
  assert.equal(error.code, "agy_acp_empty_turn");
  assert.equal(error.status, 502);
  assert.equal(turn.state, "failed");
  assert.equal(cleared(), 1);
});

test("a turn whose tool attempt was denied and that then ends empty fails with the denial in detail", async () => {
  const { turn } = harness(async ({ options, thought }) => {
    thought("I will read the README.");
    assert.equal(
      await options.onPermission?.({
        title: "read_file",
        kind: "read",
        rawInput: { path: "/secret/README" },
      }),
      false
    );
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  const error = emptyTurnError(await collect(turn));
  assert.equal(error.code, "agy_acp_empty_turn");
  assert.match(error.detail ?? "", /denied=1/);
  assert.doesNotMatch(error.detail ?? "", /secret/);
});

test("an empty turn ending on a token cap or refusal keeps its own finish reason", async () => {
  for (const stopReason of ["max_tokens", "refusal"]) {
    const { turn } = harness(async ({ thought }) => {
      thought("thinking");
      return { stopReason, usage: null };
    });
    turn.start();
    const events = await collect(turn);
    assert.deepEqual(events.at(-1), { type: "done", stopReason, usage: null });
  }
});

test("a continuation leg may end without text, unless a tool attempt was denied", async () => {
  for (const deny of [false, true]) {
    const { turn } = harness(async ({ options, broker }) => {
      const rawInput = { calls: [{ name: "get_weather", arguments: { city: "Austin" } }] };
      assert.equal(await options.onPermission?.({ rawInput }), true);
      await broker().onCall("submit_tool_batch", rawInput);
      if (deny) {
        assert.equal(await options.onPermission?.({ rawInput: { command: "ls" } }), false);
      }
      return { stopReason: "end_turn", usage: null };
    });
    turn.start();
    assert.equal((await collect(turn)).at(-1)?.type, "tool_calls");
    turn.submitToolResults([{ toolCallId: "call_1", content: "sunny" }]);
    const second = await collect(turn);
    if (deny) assert.equal(emptyTurnError(second).code, "agy_acp_empty_turn");
    else assert.deepEqual(second, [{ type: "done", stopReason: "end_turn", usage: null }]);
  }
});

// agy gives up on an MCP call after ~3 min (prod 2026-12-16: every denial came 184-195 s after
// the last approved batch). The model then submits the same batch again while the client is
// still running it; denying that cancelled the cascade and failed the turn as empty.
test("a batch re-submitted while the client still runs the first one joins that batch", async () => {
  let resubmit: () => void = () => {};
  const resubmitted = new Promise<void>((resolve) => {
    resubmit = resolve;
  });
  let retryReply: { text: string; isError: boolean } | null = null;
  let retryApproved: boolean | null = null;
  const { turn } = harness(async ({ options, broker, text }) => {
    const rawInput = { calls: [{ name: "get_weather", arguments: { city: "Austin" } }] };
    assert.equal(await options.onPermission?.({ rawInput }), true);
    // agy abandons this call on its own MCP timeout; its result is never read.
    void broker().onCall("submit_tool_batch", rawInput);
    await resubmitted;
    retryApproved = await options.onPermission?.({ title: "submit_tool_batch", rawInput });
    if (!retryApproved) return { stopReason: "end_turn", usage: null };
    retryReply = await broker().onCall("submit_tool_batch", rawInput);
    text("Sunny.");
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  const first = await collect(turn);
  assert.equal(first.at(-1)?.type, "tool_calls");
  resubmit();
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(retryApproved, true);
  assert.equal(turn.state, "awaiting_tools");
  assert.deepEqual(turn.pendingToolCallIds, ["call_1"]);

  turn.submitToolResults([{ toolCallId: "call_1", content: "sunny" }]);
  const second = await collect(turn);
  assert.deepEqual(second, [
    { type: "text", text: "Sunny." },
    { type: "done", stopReason: "end_turn", usage: null },
  ]);
  assert.ok(retryReply, "the re-submitted call must be answered");
  assert.equal(retryReply.isError, false);
  assert.deepEqual(JSON.parse(retryReply.text).results, [
    { name: "get_weather", content: "sunny" },
  ]);
});

test("the done event carries the largest context agy reported in usage_update", async () => {
  const { turn } = harness(async ({ options, text }) => {
    for (const used of [10_572, 30_000, 20_000]) {
      options.onUpdate?.({ sessionUpdate: "usage_update", used, size: 1_048_576 });
    }
    text("Done.");
    return { stopReason: "end_turn", usage: { inputTokens: 60_572 } };
  });
  turn.start();
  assert.deepEqual((await collect(turn)).at(-1), {
    type: "done",
    stopReason: "end_turn",
    usage: { inputTokens: 60_572 },
    contextTokens: 30_000,
  });
});

test("a denied permission is logged at warn level with metadata only", async (t) => {
  const lines: string[] = [];
  for (const level of ["log", "info", "warn", "error", "debug"] as const) {
    t.mock.method(console, level, (...args: unknown[]) => {
      lines.push(
        `${level}: ${args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")}`
      );
    });
  }
  const { turn } = harness(async ({ options, text }) => {
    await options.onPermission?.({
      title: "run_command",
      kind: "execute",
      rawInput: { command: "cat /secret-token" },
    });
    text("ok");
    return { stopReason: "end_turn", usage: null };
  });
  turn.start();
  await collect(turn);
  const denied = lines.filter((line) => line.includes("permission denied"));
  assert.equal(denied.length, 1, lines.join("\n"));
  assert.match(denied[0], /^warn: /);
  assert.match(denied[0], /run_command/);
  assert.doesNotMatch(denied[0], /secret-token/);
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

// --- Upstream quota: agy retries 429s silently, reporting them only in its log ---

type Retry = { chain: string; attempt: number; httpStatus: number; reason: string };

function quotaHarness(script: Script, extra: Partial<Record<string, unknown>> = {}) {
  const listeners = new Set<(retry: Retry) => void>();
  const base = harness(script, extra);
  // Rebuild the turn with a driver that can broadcast agy's retry signals.
  const supervisor = {
    ...base.supervisor,
    onUpstreamRetry: (listener: (retry: Retry) => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
  const turn = new AgyAcpTurn({
    supervisor,
    binding: {
      mcpServer: {},
      setCatalog: () => {},
      catalogListedAt: () => null,
      setTurn: () => {},
      clearTurn: () => {},
      revoke: () => {},
    },
    sessionId: "s-1",
    prompt: [{ type: "text", text: "hi" }],
    parallelToolCalls: true,
    ...extra,
  });
  const retry = (chain: string, attempt: number, httpStatus = 429) => {
    for (const listener of [...listeners]) {
      listener({ chain, attempt, httpStatus, reason: "ResourceExhausted" });
    }
  };
  return { turn, retry, listeners };
}

/** A prompt that stays silent until cancelled, like agy while it retries a 429. */
function silentUntilCancelled(seen: { aborted?: boolean }): Script {
  return ({ options }) =>
    new Promise((resolve) => {
      options.signal?.addEventListener("abort", () => {
        seen.aborted = true;
        resolve({ stopReason: "cancelled", usage: null });
      });
    });
}

test("fails fast with a 429 when agy retries a quota error twice on a silent turn", async () => {
  const seen: { aborted?: boolean } = {};
  const { turn, retry, listeners } = quotaHarness(silentUntilCancelled(seen));
  turn.start();
  const events = collect(turn);
  retry("17366", 1);
  retry("17366", 2);
  const [event] = await events;
  assert.equal(event.type, "error");
  const error = event.error as InstanceType<typeof AgyAcpBridgeError>;
  assert.equal(error.code, "agy_acp_quota_exhausted");
  assert.equal(error.status, 429);
  assert.match(error.detail ?? "", /HTTP 429 ResourceExhausted, attempt 2/);
  assert.equal(seen.aborted, true, "agy's run must be cancelled so it stops retrying");
  assert.equal(turn.state, "failed");
  assert.equal(listeners.size, 0, "the turn stops listening once it ends");
});

test("a single 429 that agy recovers from does not fail the turn", async () => {
  let release: () => void = () => {};
  const { turn, retry } = quotaHarness(
    ({ text }) =>
      new Promise((resolve) => {
        release = () => {
          text("OK");
          resolve({ stopReason: "end_turn", usage: null });
        };
      })
  );
  turn.start();
  const events = collect(turn);
  retry("17366", 1);
  release();
  assert.deepEqual(
    (await events).map((e) => e.type),
    ["text", "done"]
  );
});

test("model output between retries means the chain belongs to another conversation", async () => {
  let release: () => void = () => {};
  let think: () => void = () => {};
  const { turn, retry } = quotaHarness(
    ({ thought, text }) =>
      new Promise((resolve) => {
        think = () => thought("working");
        release = () => {
          text("answer");
          resolve({ stopReason: "end_turn", usage: null });
        };
      })
  );
  turn.start();
  const events = collect(turn);
  retry("900", 1);
  think();
  retry("900", 2);
  retry("900", 3);
  release();
  assert.deepEqual(
    (await events).map((e) => e.type),
    ["reasoning", "text", "done"]
  );
});

test("ignores a retry chain that started before the turn, and non-quota retries", async () => {
  let release: () => void = () => {};
  const { turn, retry } = quotaHarness(
    ({ text }) =>
      new Promise((resolve) => {
        release = () => {
          text("answer");
          resolve({ stopReason: "end_turn", usage: null });
        };
      })
  );
  turn.start();
  const events = collect(turn);
  retry("old", 4);
  retry("old", 5);
  retry("capacity", 1, 503);
  retry("capacity", 2, 503);
  release();
  assert.deepEqual(
    (await events).map((e) => e.type),
    ["text", "done"]
  );
});

test("a turn waiting on client tools ignores retry signals", async () => {
  const { turn, retry } = quotaHarness(async ({ options }) => {
    await new Promise((resolve) => options.signal?.addEventListener("abort", resolve));
    return { stopReason: "cancelled", usage: null };
  });
  // Drivers without onUpstreamRetry (older supervisors, other tests) keep working.
  const plain = harness(async ({ text }) => {
    text("answer");
    return { stopReason: "end_turn", usage: null };
  });
  plain.turn.start();
  assert.deepEqual(
    (await collect(plain.turn)).map((e) => e.type),
    ["text", "done"]
  );
  turn.start();
  turn.cancel();
  retry("17366", 1);
  retry("17366", 2);
  assert.equal(turn.state, "failed");
});

test("exposes failureCode once a turn fails and null while healthy", async () => {
  const { turn } = harness(async ({ options }) => {
    await options.onPermission?.({ title: "run_command", kind: "other", rawInput: { cmd: "ls" } });
    return { stopReason: "end_turn", usage: null };
  });
  assert.equal(turn.failureCode, null);
  turn.start();
  await collect(turn);
  assert.equal(turn.state, "failed");
  assert.equal(turn.failureCode, "agy_acp_empty_turn");
});
