import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog } from "../../helpers/fakeAgyAcp.ts";

const { AgyAcpConnectionRuntime, renderAgyAcpClientInstructions } =
  await import("../../../open-sse/services/antigravityAgyAcpRuntime.ts");

type Runtime = InstanceType<typeof AgyAcpConnectionRuntime>;
type JsonRecord = Record<string, unknown>;

const runtimes: Runtime[] = [];
const roots: string[] = [];

test.afterEach(async () => {
  await Promise.all(runtimes.splice(0).map((runtime) => runtime.dispose()));
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

function fixture(binaryOverride?: string, scenario = "normal", extra: JsonRecord = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-runtime-"));
  roots.push(root);
  const fake = createFakeAgyAcp(root, scenario);
  const runtime = new AgyAcpConnectionRuntime({
    ...fake,
    binaryPath: binaryOverride ?? fake.binaryPath,
    cwd: root,
    startupTimeoutMs: 3_000,
    requestTimeoutMs: 3_000,
    toolTimeoutMs: 3_000,
    logPollIntervalMs: 20,
    toolsRetryBackoffMs: 20,
    ...extra,
  });
  runtimes.push(runtime);
  return { root, profileDir: fake.profileDir, runtime };
}

const scope = { ownerId: "key-1", connectionId: "conn-1", conversationId: "conv-1" };
const model = "gemini-4-neon-high";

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

async function json(response: Response): Promise<JsonRecord> {
  return (await response.json()) as JsonRecord;
}

async function sse(response: Response): Promise<unknown[]> {
  const text = await response.text();
  return text
    .split("\n\n")
    .filter(Boolean)
    .map((frame) => frame.replace(/^data: /, ""))
    .map((data) => (data === "[DONE]" ? data : JSON.parse(data)));
}

function prompts(profileDir: string) {
  return readFakeAgyLog(profileDir, "frames.jsonl").filter(
    (frame) => frame.method === "session/prompt"
  );
}

function sessionsCreated(profileDir: string) {
  return readFakeAgyLog(profileDir, "frames.jsonl").filter(
    (frame) => frame.method === "session/new"
  ).length;
}

test("answers a non-streaming chat and reuses the ACP session for the follow-up", async () => {
  const { profileDir, runtime } = fixture();
  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(first.status, 200);
  const completion = await json(first);
  assert.deepEqual((completion.choices as JsonRecord[])[0].message, {
    role: "assistant",
    content: "hello",
  });

  const second = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      messages: [
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello (client re-serialized)" },
        { role: "user", content: "again" },
      ],
    },
  });
  assert.equal(second.status, 200);
  assert.equal(sessionsCreated(profileDir), 1);
  const lastPrompt = prompts(profileDir).at(-1)?.params as JsonRecord;
  assert.deepEqual(lastPrompt.prompt, [{ type: "text", text: "again" }]);
});

test("starts a fresh session seeded with a transcript when history diverges", async () => {
  const { profileDir, runtime } = fixture();
  await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      messages: [
        { role: "user", content: "hi (edited)" },
        { role: "assistant", content: "hello" },
        { role: "user", content: "next" },
      ],
    },
  });
  assert.equal(response.status, 200);
  assert.equal(sessionsCreated(profileDir), 2);
  const prompt = (prompts(profileDir).at(-1)?.params as JsonRecord).prompt as JsonRecord[];
  assert.match(String(prompt[0].text), /User:\nhi \(edited\)/);
  assert.deepEqual(prompt.at(-1), { type: "text", text: "next" });
});

test("bridges a parallel client tool batch across two streaming HTTP requests", async () => {
  const { profileDir, runtime } = fixture();
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({
      calls: [
        { name: "get_weather", arguments: { city: "Austin" } },
        { name: "get_calendar", arguments: { date: "2026-11-28" } },
      ],
    })
  );
  const messages: JsonRecord[] = [{ role: "user", content: "use tools please" }];
  const tools = [weatherTool, calendarTool];

  const first = await sse(
    await runtime.chat({ scope, model, stream: true, body: { messages, tools } })
  );
  const choices = first
    .filter((frame) => frame !== "[DONE]")
    .map((frame) => ((frame as JsonRecord).choices as JsonRecord[])[0]);
  const toolDelta = choices.find((choice) => (choice.delta as JsonRecord).tool_calls);
  const toolCalls = (toolDelta?.delta as JsonRecord).tool_calls as Array<{
    id: string;
    function: { name: string; arguments: string };
  }>;
  assert.deepEqual(
    toolCalls.map((call) => [call.function.name, JSON.parse(call.function.arguments)]),
    [
      ["get_weather", { city: "Austin" }],
      ["get_calendar", { date: "2026-11-28" }],
    ]
  );
  assert.equal(choices.at(-1)?.finish_reason, "tool_calls");
  assert.equal(first.at(-1), "[DONE]");

  const [listed] = readFakeAgyLog(profileDir, "mcp-tools.jsonl");
  assert.deepEqual(
    ((listed.tools as JsonRecord[]) ?? []).map((tool) => tool.name),
    ["submit_tool_batch"]
  );

  const second = await sse(
    await runtime.chat({
      scope,
      model,
      stream: true,
      body: {
        tools,
        messages: [
          ...messages,
          {
            role: "assistant",
            content: "Let me check. ",
            tool_calls: toolCalls.map((call) => ({ ...call, type: "function" })),
          },
          { role: "tool", tool_call_id: toolCalls[1].id, content: "no meetings" },
          { role: "tool", tool_call_id: toolCalls[0].id, content: "sunny" },
        ],
      },
    })
  );
  const text = second
    .filter((frame) => frame !== "[DONE]")
    .map((frame) => ((frame as JsonRecord).choices as JsonRecord[])[0].delta as JsonRecord)
    .map((delta) => delta.content ?? "")
    .join("");
  assert.match(text, /tool results: /);
  assert.deepEqual(JSON.parse(text.replace("tool results: ", "")), {
    results: [
      { name: "get_weather", content: "sunny" },
      { name: "get_calendar", content: "no meetings" },
    ],
  });
  assert.equal(second.at(-1), "[DONE]");
  assert.equal(prompts(profileDir).length, 1, "the tool round trip stays in one ACP prompt");
});

test("fails closed when tool results arrive with no live paused turn", async () => {
  const { runtime } = fixture();
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      messages: [
        { role: "user", content: "x" },
        {
          role: "assistant",
          content: null,
          tool_calls: [
            { id: "call_x", type: "function", function: { name: "a", arguments: "{}" } },
          ],
        },
        { role: "tool", tool_call_id: "call_x", content: "done" },
      ],
    },
  });
  assert.equal(response.status, 409);
  assert.equal(((await json(response)).error as JsonRecord).code, "agy_acp_continuation_lost");
});

test("rejects unknown models and unsupported parameters with typed 422 errors", async () => {
  const { runtime } = fixture();
  const unknownModel = await runtime.chat({
    scope,
    model: "not-a-model",
    stream: false,
    body: { messages: [{ role: "user", content: "x" }] },
  });
  assert.equal(unknownModel.status, 422);
  assert.equal(((await json(unknownModel)).error as JsonRecord).code, "agy_acp_model_unavailable");

  const seed = await runtime.chat({
    scope: { ...scope, conversationId: "conv-2" },
    model,
    stream: false,
    body: { seed: 1, messages: [{ role: "user", content: "x" }] },
  });
  assert.equal(seed.status, 422);
  assert.equal(((await json(seed)).error as JsonRecord).code, "agy_acp_unsupported_parameter");
});

test("selects a different discovered model before prompting", async () => {
  const { profileDir, runtime } = fixture();
  const response = await runtime.chat({
    scope,
    model: "claude-sonnet-4-6",
    stream: false,
    body: { messages: [{ role: "user", content: "x" }] },
  });
  assert.equal(response.status, 200);
  const setModel = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "session/set_model"
  );
  assert.equal((setModel?.params as JsonRecord).modelId, "claude-sonnet-4-6");
});

test("reports a missing agy binary as a local 424 that cannot trip provider resilience", async () => {
  const { root, runtime } = fixture();
  void root;
  const broken = new AgyAcpConnectionRuntime({
    binaryPath: path.join(os.tmpdir(), "definitely-missing-agy-binary"),
    profileDir: path.join(roots[0], "broken-profile"),
    cwd: roots[0],
    startupTimeoutMs: 2_000,
  });
  runtimes.push(broken);
  void runtime;
  const response = await broken.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "x" }] },
  });
  assert.equal(response.status, 424);
  const error = (await json(response)).error as JsonRecord;
  assert.match(String(error.code), /^agy_acp_/);
  assert.doesNotMatch(JSON.stringify(error), /definitely-missing/);
});

test("starts a fresh session when the client's tool catalog changes, since agy caches MCP tools", async () => {
  const { profileDir, runtime } = fixture();
  const ask = (tools: unknown[]) =>
    runtime.chat({
      scope,
      model,
      stream: false,
      body: {
        tools,
        messages:
          tools.length === 1
            ? [{ role: "user", content: "hi" }]
            : [
                { role: "user", content: "hi" },
                { role: "assistant", content: "hello" },
                { role: "user", content: "again" },
              ],
      },
    });
  assert.equal((await ask([weatherTool])).status, 200);
  assert.equal((await ask([weatherTool, calendarTool])).status, 200);
  assert.equal(sessionsCreated(profileDir), 2);
  // agy reuses an already loaded server with the same descriptor, so a changed catalog must
  // reach agy under a new descriptor to be listed at all.
  const listings = readFakeAgyLog(profileDir, "mcp-tools.jsonl").filter((entry) => entry.tools);
  assert.equal(listings.length, 2);
  const description = (listing: Record<string, unknown>) =>
    String(((listing.tools as Array<{ description?: string }>)[0] ?? {}).description);
  assert.doesNotMatch(description(listings[0]), /get_calendar/);
  assert.match(description(listings[1]), /get_calendar/);
});

test("discloses unenforced token caps in a response header instead of rejecting", async () => {
  const { runtime } = fixture();
  for (const stream of [false, true]) {
    const response = await runtime.chat({
      scope: { ...scope, conversationId: `caps-${stream}` },
      model,
      stream,
      body: { max_tokens: 64, messages: [{ role: "user", content: "hi" }] },
    });
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("x-agy-acp-ignored-params"), "max_tokens");
    await response.text();
  }
});

for (const stream of [true, false]) {
  test(`returns an upstream quota failure as HTTP 429 in seconds (stream=${stream})`, async () => {
    const { runtime, profileDir } = fixture(undefined, "quota-429");
    const started = Date.now();
    const response = await runtime.chat({
      scope,
      model,
      stream,
      body: { model, stream, messages: [{ role: "user", content: "hi" }] },
    });
    assert.equal(response.status, 429);
    assert.equal(response.headers.get("content-type"), "application/json");
    const body = await json(response);
    assert.deepEqual(body.error, {
      message: "Antigravity quota is exhausted for this account and model; try again later",
      type: "agy_acp_error",
      code: "agy_acp_quota_exhausted",
    });
    assert.ok(Date.now() - started < 2_500, "fails on agy's 2nd retry, not after its 7th");
    const deadline = Date.now() + 2_000;
    while (
      !readFakeAgyLog(profileDir, "frames.jsonl").some((f) => f.method === "session/cancel") &&
      Date.now() < deadline
    ) {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    assert.ok(
      readFakeAgyLog(profileDir, "frames.jsonl").some((f) => f.method === "session/cancel"),
      "agy is told to stop retrying"
    );

    // The conversation is usable again right away (no stuck "running" turn).
    const again = await runtime.chat({
      scope,
      model,
      stream: false,
      body: { model, messages: [{ role: "user", content: "hi" }] },
    });
    assert.equal(again.status, 429);
  });
}

// 2026-12-19: on a spent daily quota agy does not retry; it sends the notice as message text
// and ends the turn normally. Relayed as a 200 answer, a combo never fell back.
for (const scenario of ["quota-notice", "quota-lead-whitespace"]) {
  for (const stream of [true, false]) {
    test(`returns agy's quota notice as HTTP 429, not as an answer (${scenario}, stream=${stream})`, async () => {
      const { runtime } = fixture(undefined, scenario);
      const response = await runtime.chat({
        scope,
        model,
        stream,
        body: { model, stream, messages: [{ role: "user", content: "hi" }] },
      });
      assert.equal(response.status, 429);
      const body = await json(response);
      assert.equal(body.error.code, "agy_acp_quota_exhausted");
      assert.doesNotMatch(JSON.stringify(body), /Individual quota reached/);
    });
  }
}

for (const [scenario, expected] of [
  ["warning-answer", "\u26a0 Careful: this deletes files."],
  ["quota-mention", "Sure. \u26a0 Individual quota reached is what Antigravity prints."],
]) {
  test(`relays an answer that only looks like the quota notice (${scenario})`, async () => {
    const { runtime } = fixture(undefined, scenario);
    const response = await runtime.chat({
      scope,
      model,
      stream: false,
      body: { model, messages: [{ role: "user", content: "hi" }] },
    });
    assert.equal(response.status, 200);
    const body = await json(response);
    assert.equal(body.choices[0].message.content, expected);
  });
}

test("a slow stream still gets its 200 headers after the bounded hold", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-runtime-"));
  roots.push(root);
  const fake = createFakeAgyAcp(root, "quota-429");
  const runtime = new AgyAcpConnectionRuntime({
    ...fake,
    cwd: root,
    startupTimeoutMs: 3_000,
    requestTimeoutMs: 3_000,
    toolTimeoutMs: 3_000,
    // No log polling: the turn stays silent, like a long think with no output yet.
    logPollIntervalMs: 60_000,
    streamHeaderHoldMs: 100,
  });
  runtimes.push(runtime);
  const started = Date.now();
  const response = await runtime.chat({
    scope,
    model,
    stream: true,
    body: { model, stream: true, messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("content-type"), "text/event-stream");
  assert.ok(Date.now() - started < 1_500);
  await response.body?.cancel();
});

// Antigravity answers a fake 429 RESOURCE_EXHAUSTED when the *system instruction* carries
// patterns of third-party harnesses (OpenCode's own prompt, 2026-11-29), but lets the same text
// through in a user turn. So client instructions open the session's first user turn instead.
test("delivers client system instructions in the first user turn, never as agy's system prompt", async () => {
  const { profileDir, runtime } = fixture();
  const system = "You are an AI agent running in OpenCode.\ntools.opencode.session_move({})";
  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      messages: [
        { role: "system", content: system },
        { role: "user", content: "hi" },
      ],
    },
  });
  assert.equal(first.status, 200);
  const created = readFakeAgyLog(profileDir, "frames.jsonl").find((f) => f.method === "session/new")
    ?.params as JsonRecord;
  assert.equal(created._meta, undefined, "no system prompt append sent to agy");
  const opening = prompts(profileDir).at(-1)?.params as JsonRecord;
  const blocks = opening.prompt as JsonRecord[];
  assert.equal(blocks.length, 2);
  assert.match(String(blocks[0].text), /system instructions/i);
  assert.ok(String(blocks[0].text).includes(system), "instructions are passed word for word");
  assert.deepEqual(blocks[1], { type: "text", text: "hi" });

  // The same conversation continues in the same agy session: not repeated.
  const second = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      messages: [
        { role: "system", content: system },
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello" },
        { role: "user", content: "again" },
      ],
    },
  });
  assert.equal(second.status, 200);
  assert.equal(sessionsCreated(profileDir), 1);
  assert.deepEqual((prompts(profileDir).at(-1)?.params as JsonRecord).prompt, [
    { type: "text", text: "again" },
  ]);
});

test("changed client instructions open a fresh session that receives the new ones", async () => {
  const { profileDir, runtime } = fixture();
  const ask = (system: string) =>
    runtime.chat({
      scope,
      model,
      stream: false,
      body: {
        messages: [
          { role: "system", content: system },
          { role: "user", content: "hi" },
        ],
      },
    });
  assert.equal((await ask("Be brief.")).status, 200);
  assert.equal((await ask("Be thorough.")).status, 200);
  assert.equal(sessionsCreated(profileDir), 2);
  const blocks = (prompts(profileDir).at(-1)?.params as JsonRecord).prompt as JsonRecord[];
  assert.ok(String(blocks[0].text).includes("Be thorough."));
  assert.ok(!String(blocks[0].text).includes("Be brief."));
});

test("a reasoning-only agy turn is a local 424 so a combo falls back, not a silent 200", async () => {
  const { runtime } = fixture(undefined, "reasoning-only");
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(response.status, 424);
  const body = await json(response);
  assert.equal((body.error as JsonRecord).code, "agy_acp_empty_turn");
});

test("a streamed reasoning-only turn that fails within the header hold is a 424, not a 200", async () => {
  const { runtime } = fixture(undefined, "reasoning-only");
  const response = await runtime.chat({
    scope,
    model,
    stream: true,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(response.status, 424);
  assert.equal(((await json(response)).error as JsonRecord).code, "agy_acp_empty_turn");
});

test("held reasoning is replayed in order once the answer starts", async () => {
  const { runtime } = fixture(undefined, "reasoning-text");
  const response = await runtime.chat({
    scope,
    model,
    stream: true,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(response.status, 200);
  const deltas = (await sse(response))
    .filter((frame): frame is JsonRecord => typeof frame === "object")
    .map((frame) => ((frame.choices as JsonRecord[])[0].delta as JsonRecord) ?? {});
  assert.deepEqual(
    deltas.filter((delta) => delta.reasoning_content || delta.content),
    [{ reasoning_content: "Let me look." }, { content: "Found it." }]
  );
});

test("after the hold, a reasoning-only turn ends its stream with an error frame, never stop", async () => {
  const { runtime } = fixture(undefined, "reasoning-only", { streamHeaderHoldMs: 50 });
  const response = await runtime.chat({
    scope,
    model,
    stream: true,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(response.status, 200);
  const frames = await sse(response);
  const last = frames.at(-1) as JsonRecord;
  assert.equal((last.error as JsonRecord | undefined)?.code, "agy_acp_empty_turn");
  assert.ok(!frames.includes("[DONE]"));
  assert.ok(
    frames.some(
      (frame) =>
        typeof frame === "object" &&
        ((frame as JsonRecord).choices as JsonRecord[] | undefined)?.[0]?.delta &&
        (((frame as JsonRecord).choices as JsonRecord[])[0].delta as JsonRecord)
          .reasoning_content === "Let me look."
    )
  );
  assert.ok(
    !frames.some(
      (frame) =>
        typeof frame === "object" &&
        ((frame as JsonRecord).choices as JsonRecord[] | undefined)?.[0]?.finish_reason === "stop"
    )
  );
});

test("recreates the session once when agy did not load the client-tool server in time", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-preload-timeout-once");
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }], tools: [weatherTool] },
  });
  assert.equal(response.status, 200);
  assert.equal(sessionsCreated(profileDir), 2);
  const promptFrames = prompts(profileDir);
  assert.equal(promptFrames.length, 1);
  assert.equal((promptFrames[0].params as JsonRecord).sessionId, "session-2");
});

test("fails fast with a retryable error when agy keeps missing the client-tool server", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-preload-timeout");
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }], tools: [weatherTool] },
  });
  assert.equal(response.status, 424);
  assert.equal(((await json(response)).error as JsonRecord).code, "agy_acp_tools_unavailable");
  assert.equal(sessionsCreated(profileDir), 3);
  assert.equal(prompts(profileDir).length, 0, "never prompt a session without the client tools");
});

test("a tool-free request does not depend on the client-tool server listing", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-preload-timeout");
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }] },
  });
  assert.equal(response.status, 200);
  assert.equal(sessionsCreated(profileDir), 1);
});

test("a new session reusing agy's already loaded client-tool server is not rejected", async () => {
  const { profileDir, runtime } = fixture();
  const ask = (messages: JsonRecord[]) =>
    runtime.chat({ scope, model, stream: false, body: { tools: [weatherTool], messages } });
  assert.equal((await ask([{ role: "user", content: "hi" }])).status, 200);
  // Diverged history forces a fresh session on the same binding and catalog.
  const second = await ask([
    { role: "user", content: "a different opening" },
    { role: "assistant", content: "hello" },
    { role: "user", content: "again" },
  ]);
  assert.equal(second.status, 200, JSON.stringify(await second.clone().json()));
  assert.equal(sessionsCreated(profileDir), 2);
  const entries = readFakeAgyLog(profileDir, "mcp-tools.jsonl");
  assert.equal(entries.filter((entry) => entry.tools).length, 1, "agy listed only once");
  assert.equal(entries.filter((entry) => entry.reused).length, 1);
});

test("a preload timeout after a healthy session in the same conversation is still caught", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-preload-timeout");
  // Tool-free first turn: nothing to verify, nothing loaded.
  assert.equal(
    (
      await runtime.chat({
        scope,
        model,
        stream: false,
        body: { messages: [{ role: "user", content: "hi" }] },
      })
    ).status,
    200
  );
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      tools: [weatherTool],
      messages: [
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello" },
        { role: "user", content: "again" },
      ],
    },
  });
  assert.equal(response.status, 424);
  assert.equal(((await json(response)).error as JsonRecord).code, "agy_acp_tools_unavailable");
  assert.equal(prompts(profileDir).length, 1);
});

test("serves a tier-suffixed model despite a different effort and discloses the effort as ignored", async () => {
  const { profileDir, runtime } = fixture();
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }], reasoning_effort: "medium" },
  });
  assert.equal(response.status, 200, JSON.stringify(await response.clone().json()));
  assert.match(response.headers.get("x-agy-acp-ignored-params") ?? "", /reasoning_effort/);
  assert.equal(prompts(profileDir).length, 1);
});

const toolTurn = (runtime: Runtime) =>
  runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }], tools: [weatherTool] },
  });

// Prod 2026-12-15 07:56Z: listings at 4.2 and 4.7 s were inside agy's ~5 s deadline (agy used the
// tools) but over our own 4 s cutoff, and the retry reused that loaded server without listing.
test("a slow listing that agy accepted is not rejected by a local cutoff", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-slow-list", {
    mcpPreloadDeadlineMs: 100,
  });
  const response = await toolTurn(runtime);
  assert.equal(response.status, 200, JSON.stringify(await response.clone().json()));
  assert.equal(sessionsCreated(profileDir), 1);
});

test("a listing agy cancelled at its deadline is a missing client-tool server", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-list-cancelled");
  const response = await toolTurn(runtime);
  assert.equal(response.status, 424);
  assert.equal(((await json(response)).error as JsonRecord).code, "agy_acp_tools_unavailable");
  assert.equal(prompts(profileDir).length, 0, "never prompt a session without the client tools");
});

test("two preload misses in a row still succeed on a bounded third session", async () => {
  const { profileDir, runtime } = fixture(undefined, "mcp-preload-timeout-twice");
  const response = await toolTurn(runtime);
  assert.equal(response.status, 200, JSON.stringify(await response.clone().json()));
  assert.equal(sessionsCreated(profileDir), 3);
});

// OpenCode compaction (2026-12-16): the summary request got a tool call back, so OpenCode sent
// its nudge as [..., summary prompt, nudge] without that reply. The user/tool history matched,
// so the bridge reused the agy session holding the abandoned tool call, and the summary came
// back in an old template. Only a strict continuation of a finished turn may reuse a session.
test("a request after an abandoned tool batch starts a fresh session with the full request", async () => {
  const { profileDir, runtime } = fixture();
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({ calls: [{ name: "get_weather", arguments: { city: "Austin" } }] })
  );
  const compaction: JsonRecord[] = [
    { role: "system", content: "You are a coding agent." },
    { role: "user", content: "earlier work" },
    { role: "assistant", content: "done earlier" },
    { role: "user", content: "use tools if needed, then summarize the conversation above" },
  ];
  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: compaction, tools: [weatherTool] },
  });
  const choice = ((await json(first)).choices as JsonRecord[])[0];
  assert.equal(choice.finish_reason, "tool_calls");

  const nudge = "Return the summary as text using the exact section headings.";
  const second = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [...compaction, { role: "user", content: nudge }], tools: [weatherTool] },
  });
  assert.equal(second.status, 200, JSON.stringify(await second.clone().json()));
  assert.equal(sessionsCreated(profileDir), 2, "the abandoned session must not be reused");
  const prompt = (prompts(profileDir).at(-1)?.params as JsonRecord).prompt as JsonRecord[];
  const opening = prompt.map((block) => String(block.text)).join("\n");
  assert.match(opening, /User:\nearlier work/);
  assert.match(opening, /summarize the conversation above/);
  assert.deepEqual(prompt.at(-1), { type: "text", text: nudge });
});

test("a tool-free request opens its session without the client-tool server", async () => {
  const { profileDir, runtime } = fixture();
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { messages: [{ role: "user", content: "summarize" }] },
  });
  assert.equal(response.status, 200);
  const opened = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "session/new"
  );
  assert.deepEqual((opened?.params as JsonRecord).mcpServers, []);
});

// 2026-12-19: one agy process kept 242 sessions, each with its mcp-shim (~2.5 GB), until the
// pod's memory guard shed all chat traffic. agy now restarts once it opened enough sessions.
function frames(profileDir: string, method: string) {
  return readFakeAgyLog(profileDir, "frames.jsonl").filter((frame) => frame.method === method);
}

test("restarts agy once it opened enough sessions, and an idle conversation resumes", async () => {
  const { profileDir, runtime } = fixture(undefined, "normal", { recycleAfterSessions: 2 });
  const ask = (conversationId: string, messages: JsonRecord[]) =>
    runtime.chat({
      scope: { ...scope, conversationId },
      model,
      stream: false,
      body: { messages },
    });
  assert.equal((await ask("conv-a", [{ role: "user", content: "hi" }])).status, 200);
  assert.equal((await ask("conv-b", [{ role: "user", content: "hi" }])).status, 200);
  const sessionA = (frames(profileDir, "session/prompt")[0].params as JsonRecord).sessionId;
  assert.equal(runtime.supervisor.generation, 1);

  const resumed = await ask("conv-a", [
    { role: "user", content: "hi" },
    { role: "assistant", content: "hello" },
    { role: "user", content: "again" },
  ]);
  assert.equal(resumed.status, 200);
  assert.equal(runtime.supervisor.generation, 2, "a new agy process");
  assert.equal(frames(profileDir, "initialize").length, 2);
  const loads = frames(profileDir, "session/load");
  assert.deepEqual(
    loads.map((frame) => (frame.params as JsonRecord).sessionId),
    [sessionA],
    "the idle conversation is loaded into the new process, not restarted"
  );
  const lastPrompt = frames(profileDir, "session/prompt").at(-1)?.params as JsonRecord;
  assert.deepEqual(lastPrompt.prompt, [{ type: "text", text: "again" }]);
});

test("never restarts agy under a running turn; past the hard cap new work is a local 424 a combo falls back on", async () => {
  const { runtime } = fixture(undefined, "slow", {
    recycleAfterSessions: 1,
    recycleHardCapSessions: 2,
    streamHeaderHoldMs: 50,
  });
  const open = (conversationId: string) =>
    runtime.chat({
      scope: { ...scope, conversationId },
      model,
      stream: true,
      body: { stream: true, messages: [{ role: "user", content: "hi" }] },
    });
  const first = await open("conv-a");
  assert.equal(first.status, 200);
  // Due for a restart, but conv-a is mid-turn: admitted below the hard cap, agy kept.
  const second = await open("conv-b");
  assert.equal(second.status, 200);
  assert.equal(runtime.supervisor.generation, 1);
  assert.equal(runtime.supervisor.isRunning, true);

  const refused = await open("conv-c");
  assert.equal(refused.status, 424);
  assert.equal((await json(refused)).error.code, "agy_acp_recycling");
  assert.equal(runtime.supervisor.isRunning, true, "the running turns are not cut off");

  await first.body?.cancel();
  await second.body?.cancel();
  const deadline = Date.now() + 2_000;
  while (runtime.supervisor.isRunning && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  assert.equal(runtime.supervisor.isRunning, false, "agy stops once the last turn ended");
});

test("renderAgyAcpClientInstructions preserves client instructions and adds built-in tool guardrails", () => {
  const system = "Follow exact policy.";
  const rendered = renderAgyAcpClientInstructions(system);
  assert.ok(rendered.includes(system), "client instructions remain word for word");
  assert.match(rendered, /run_command/);
  assert.match(rendered, /write_file/);
  assert.match(rendered, /edit_file/);
  assert.match(rendered, /search_web/);
  assert.match(rendered, /<appDataDir>\/mcp\/*/);
  assert.match(rendered, /\.system_generated\/steps\//);
  assert.match(rendered, /read_file/);
});

test("tool-enabled requests with no system prompt still receive the built-in tool guardrail", async () => {
  const { profileDir, runtime } = fixture();
  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      tools: [weatherTool],
      messages: [{ role: "user", content: "hi" }],
    },
  });
  assert.equal(response.status, 200);
  const opening = prompts(profileDir).at(-1)?.params as JsonRecord;
  const blocks = opening.prompt as JsonRecord[];
  assert.equal(blocks.length, 2);
  assert.match(String(blocks[0].text), /run_command/);
  assert.match(String(blocks[0].text), /read_file/);
  assert.match(String(blocks[0].text), /<appDataDir>\/mcp\/*/);
  assert.deepEqual(blocks[1], { type: "text", text: "hi" });
});

test("recovers on a fresh session when retrying tool_results after a denied-tool empty continuation turn", async () => {
  const { profileDir, runtime } = fixture(undefined, "tool-continuation-denied-once");
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    })
  );
  const system = "Be helpful.";
  const tools = [weatherTool];
  const leg1Messages: JsonRecord[] = [
    { role: "system", content: system },
    { role: "user", content: "use tools please" },
  ];

  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg1Messages },
  });
  assert.equal(first.status, 200);
  const firstJson = await json(first);
  const toolCalls = ((firstJson.choices as JsonRecord[])[0].message as JsonRecord)
    .tool_calls as Array<{
    id: string;
    type: string;
    function: { name: string; arguments: string };
  }>;
  assert.equal(toolCalls.length, 1);

  const leg2Messages: JsonRecord[] = [
    ...leg1Messages,
    { role: "assistant", content: "Let me check. ", tool_calls: toolCalls },
    { role: "tool", tool_call_id: toolCalls[0].id, content: "sunny and 72F" },
  ];

  // First continuation attempt: agy tries denied run_command -> agy_acp_empty_turn (424).
  const failedContinuation = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(failedContinuation.status, 424);
  assert.equal(((await json(failedContinuation)).error as JsonRecord).code, "agy_acp_empty_turn");

  // Retry of the exact same tool_results request: must recover on a fresh session instead of re-throwing!
  const recovered = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(recovered.status, 200, JSON.stringify(await recovered.clone().json()));
  assert.equal(sessionsCreated(profileDir), 2, "recovery opens a fresh ACP session");

  const recoveryPrompt = (prompts(profileDir).at(-1)?.params as JsonRecord).prompt as JsonRecord[];
  const recoveryText = recoveryPrompt.map((b) => String(b.text)).join("\n");
  assert.ok(recoveryText.includes(system), "fresh session receives client instructions");
  assert.match(recoveryText, /run_command/, "fresh session receives built-in tool guardrail");
  assert.match(recoveryText, /get_weather/, "fresh session receives prior tool call");
  assert.match(recoveryText, /sunny and 72F/, "fresh session receives the tool result");
  assert.match(recoveryText, /Continue from these tool results/i);

  // Subsequent user turn reuses the recovered session seamlessly.
  const followUp = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      tools,
      messages: [
        ...leg2Messages,
        { role: "assistant", content: "hello" },
        { role: "user", content: "thanks!" },
      ],
    },
  });
  assert.equal(followUp.status, 200);
  assert.equal(sessionsCreated(profileDir), 2, "follow-up reuses the recovered session");
});

test("recovers on a fresh session when retrying tool_results after a post-delivery rpc error", async () => {
  const { profileDir, runtime } = fixture(undefined, "tool-continuation-rpc-error-once");
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    })
  );
  const tools = [weatherTool];
  const leg1Messages: JsonRecord[] = [{ role: "user", content: "use tools please" }];
  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg1Messages },
  });
  assert.equal(first.status, 200);
  const toolCalls = (((await json(first)).choices as JsonRecord[])[0].message as JsonRecord)
    .tool_calls as Array<{
    id: string;
    type: string;
    function: { name: string; arguments: string };
  }>;
  const leg2Messages: JsonRecord[] = [
    ...leg1Messages,
    { role: "assistant", content: "Let me check. ", tool_calls: toolCalls },
    { role: "tool", tool_call_id: toolCalls[0].id, content: "cloudy" },
  ];

  const failed = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(failed.status, 424);
  assert.equal(((await json(failed)).error as JsonRecord).code, "agy_acp_rpc_error");

  const recovered = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(recovered.status, 200, JSON.stringify(await recovered.clone().json()));
  assert.equal(sessionsCreated(profileDir), 2);
});

test("preserves 409 agy_acp_continuation_lost when agy crashes while waiting for tool results", async () => {
  const { profileDir, runtime } = fixture(undefined, "tool-crash-while-awaiting");
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    })
  );
  const tools = [weatherTool];
  const leg1Messages: JsonRecord[] = [{ role: "user", content: "use tools please" }];
  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg1Messages },
  });
  assert.equal(first.status, 200);
  const toolCalls = (((await json(first)).choices as JsonRecord[])[0].message as JsonRecord)
    .tool_calls as Array<{
    id: string;
    type: string;
    function: { name: string; arguments: string };
  }>;
  // Wait for the fake agy child to crash while paused in awaiting_tools.
  await new Promise((resolve) => setTimeout(resolve, 250));

  const response = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      tools,
      messages: [
        ...leg1Messages,
        { role: "assistant", content: "Let me check. ", tool_calls: toolCalls },
        { role: "tool", tool_call_id: toolCalls[0].id, content: "sunny" },
      ],
    },
  });
  assert.equal(response.status, 409);
  assert.equal(((await json(response)).error as JsonRecord).code, "agy_acp_continuation_lost");
});

test("restores failed turn state when recovery startTurn transiently fails so a subsequent retry still recovers", async () => {
  const { profileDir, runtime } = fixture(undefined, "tool-continuation-denied-once");
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({
      calls: [{ name: "get_weather", arguments: { city: "Austin" } }],
    })
  );
  const tools = [weatherTool];
  const leg1Messages: JsonRecord[] = [{ role: "user", content: "use tools please" }];
  const first = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg1Messages },
  });
  assert.equal(first.status, 200);
  const toolCalls = (((await json(first)).choices as JsonRecord[])[0].message as JsonRecord)
    .tool_calls as Array<{
    id: string;
    type: string;
    function: { name: string; arguments: string };
  }>;
  const leg2Messages: JsonRecord[] = [
    ...leg1Messages,
    { role: "assistant", content: "Let me check. ", tool_calls: toolCalls },
    { role: "tool", tool_call_id: toolCalls[0].id, content: "sunny and 72F" },
  ];

  // Attempt 1: continuation fails with agy_acp_empty_turn after denied run_command.
  const failedContinuation = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(failedContinuation.status, 424);
  assert.equal(((await json(failedContinuation)).error as JsonRecord).code, "agy_acp_empty_turn");

  // Attempt 2: recovery startTurn transiently fails on session/new before a new side.turn is assigned.
  fs.writeFileSync(path.join(profileDir, "fail-next-session-new"), "1");
  const transientRecoveryFailure = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(transientRecoveryFailure.status, 424);
  assert.equal(
    ((await json(transientRecoveryFailure)).error as JsonRecord).code,
    "agy_acp_rpc_error"
  );

  // Attempt 3: must still recover cleanly instead of returning 409 agy_acp_continuation_lost.
  const recovered = await runtime.chat({
    scope,
    model,
    stream: false,
    body: { tools, messages: leg2Messages },
  });
  assert.equal(recovered.status, 200, JSON.stringify(await recovered.clone().json()));
  const recoveryPrompt = (prompts(profileDir).at(-1)?.params as JsonRecord).prompt as JsonRecord[];
  const recoveryText = recoveryPrompt.map((b) => String(b.text)).join("\n");
  assert.match(recoveryText, /sunny and 72F/);
  assert.match(recoveryText, /Continue from these tool results/i);

  // Subsequent user turn reuses the recovered session cleanly.
  const followUp = await runtime.chat({
    scope,
    model,
    stream: false,
    body: {
      tools,
      messages: [
        ...leg2Messages,
        { role: "assistant", content: "hello" },
        { role: "user", content: "follow-up" },
      ],
    },
  });
  assert.equal(followUp.status, 200);
});
