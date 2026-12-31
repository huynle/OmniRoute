import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog, waitForFakeAgyLog } from "../../helpers/fakeAgyAcp.ts";

const { AgyAcpConnectionRuntime } =
  await import("../../../open-sse/services/antigravityAgyAcpRuntime.ts");

type Runtime = InstanceType<typeof AgyAcpConnectionRuntime>;
type JsonRecord = Record<string, unknown>;
type ToolCall = { id: string; function: { name: string; arguments: string } };

const runtimes: Runtime[] = [];
const roots: string[] = [];

test.afterEach(async () => {
  await Promise.all(runtimes.splice(0).map((runtime) => runtime.dispose()));
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

function fixture(scenario = "normal", extra: JsonRecord = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-lanes-"));
  roots.push(root);
  const fake = createFakeAgyAcp(root, scenario);
  const runtime = new AgyAcpConnectionRuntime({
    ...fake,
    cwd: root,
    startupTimeoutMs: 3_000,
    requestTimeoutMs: 3_000,
    toolTimeoutMs: 3_000,
    logPollIntervalMs: 20,
    toolsRetryBackoffMs: 20,
    ...extra,
  });
  runtimes.push(runtime);
  return { profileDir: fake.profileDir, runtime };
}

const scope = { ownerId: "key-1", connectionId: "conn-1", conversationId: "conv-1" };
const model = "gemini-4-neon-high";
const tool = (name: string) => ({
  type: "function",
  function: { name, parameters: { type: "object", properties: { q: { type: "string" } } } },
});
const weather = tool("get_weather");
const calendar = tool("get_calendar");
const user = (content: string): JsonRecord => ({ role: "user", content });
const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function ask(runtime: Runtime, messages: JsonRecord[], tools?: unknown[], signal?: AbortSignal) {
  const body = tools ? { messages, tools } : { messages };
  return runtime.chat({ scope, model, stream: false, body, signal });
}

async function outcome(response: Response): Promise<string> {
  const body = (await response.clone().json()) as JsonRecord;
  const code = (body.error as JsonRecord | undefined)?.code;
  return code ? `${response.status} ${String(code)}` : String(response.status);
}

async function toolCalls(response: Response): Promise<ToolCall[]> {
  const body = (await response.clone().json()) as JsonRecord;
  const message = (body.choices as JsonRecord[])[0].message as JsonRecord;
  return (message.tool_calls as ToolCall[]) ?? [];
}

const frames = (profileDir: string, method: string) =>
  readFakeAgyLog(profileDir, "frames.jsonl").filter((frame) => frame.method === method);

function planTools(profileDir: string, name: string) {
  fs.writeFileSync(
    path.join(profileDir, "tool-plan.json"),
    JSON.stringify({ calls: [{ name, arguments: { q: "x" } }] })
  );
}

const answered = (messages: JsonRecord[], calls: ToolCall[], content: string): JsonRecord[] => [
  ...messages,
  {
    role: "assistant",
    content: "",
    tool_calls: calls.map((call) => ({ ...call, type: "function" })),
  },
  ...calls.map((call) => ({ role: "tool", tool_call_id: call.id, content })),
];

// Prod 2026-12-31 12:32Z: team-review requests with 16 and 13 tools took turns in one
// conversation. agy still had the first server loaded and did not list it again, and only the
// last verified catalog was remembered, so every later request with the first tools got a 424.
test("a conversation can go back to tools it used before", async () => {
  const { profileDir, runtime } = fixture();
  for (const [text, tools] of [
    ["one", [weather]],
    ["two", [calendar]],
    ["three", [weather]],
    ["four", [calendar]],
  ] as const) {
    assert.equal(await outcome(await ask(runtime, [user(text)], [...tools])), "200", text);
  }
  const entries = readFakeAgyLog(profileDir, "mcp-tools.jsonl");
  assert.deepEqual(
    entries.map((entry) => (entry.reused ? "reused" : "listed")),
    ["listed", "listed", "reused", "reused"]
  );
  assert.equal(frames(profileDir, "session/new").length, 4, "no wasted retries");
});

test("tools verified in an earlier agy process are verified again after a restart", async () => {
  const { profileDir, runtime } = fixture("normal", { recycleAfterSessions: 2 });
  for (const [text, tools] of [
    ["one", [weather]],
    ["two", [calendar]],
    ["three", [weather]],
  ] as const) {
    assert.equal(await outcome(await ask(runtime, [user(text)], [...tools])), "200", text);
  }
  assert.equal(readFakeAgyLog(profileDir, "spawns.jsonl").length, 2);
  const entries = readFakeAgyLog(profileDir, "mcp-tools.jsonl");
  assert.equal(entries.filter((entry) => entry.tools).length, 3, "listed again by the new agy");
});

// OpenCode sends the title request (no tools) and the first real request together. Both used one
// set of tools in the broker, so the later one took the tools away from the earlier one.
for (const gap of [0, 20, 60]) {
  for (const order of ["main first", "title first"]) {
    test(`two requests at once keep their own tools: ${order}, ${gap} ms apart`, async () => {
      const { profileDir, runtime } = fixture();
      planTools(profileDir, "get_weather");
      const messages = [user("use tools please")];
      const main = () => ask(runtime, messages, [weather]);
      const title = () => ask(runtime, [user("write a title")]);
      const first = order === "main first" ? main() : title();
      await pause(gap);
      const second = order === "main first" ? title() : main();
      const [a, b] = await Promise.all([first, second]);
      const [mainResponse, titleResponse] = order === "main first" ? [a, b] : [b, a];
      assert.equal(await outcome(titleResponse), "200");
      assert.equal(await outcome(mainResponse), "200");

      const calls = await toolCalls(mainResponse);
      assert.deepEqual(
        calls.map((call) => call.function.name),
        ["get_weather"]
      );
      // The result finds the turn that asked for it, whichever request came first.
      const done = await ask(runtime, answered(messages, calls, "sunny"), [weather]);
      assert.equal(await outcome(done), "200");
      assert.match(JSON.stringify(await done.json()), /sunny/);

      const withTools = frames(profileDir, "session/new").map(
        (frame) => ((frame.params as JsonRecord).mcpServers as unknown[]).length
      );
      assert.deepEqual(withTools.sort(), [0, 1], "one session each, only one with tools");
    });
  }
}

test("two requests at once with different tools each get their own tools", async () => {
  const { profileDir, runtime } = fixture();
  const [a, b] = await Promise.all([
    ask(runtime, [user("one")], [weather]),
    ask(runtime, [user("two")], [calendar]),
  ]);
  assert.deepEqual([await outcome(a), await outcome(b)], ["200", "200"]);
  const listed = readFakeAgyLog(profileDir, "mcp-tools.jsonl").map((entry) => [
    entry.sessionId,
    JSON.stringify(entry.tools).includes("get_weather") ? "weather" : "calendar",
  ]);
  const prompted = frames(profileDir, "session/prompt").map((frame) => {
    const params = frame.params as JsonRecord;
    return [
      params.sessionId,
      /\bone\b/.test(JSON.stringify(params.prompt)) ? "weather" : "calendar",
    ];
  });
  assert.deepEqual(prompted.sort(), listed.sort(), "each prompt ran in the session with its tools");
});

test("the next message continues the session of the request it follows", async () => {
  const { profileDir, runtime } = fixture();
  const [title, main] = await Promise.all([
    ask(runtime, [user("write a title")]),
    ask(runtime, [user("hi")], [weather]),
  ]);
  assert.deepEqual([await outcome(title), await outcome(main)], ["200", "200"]);
  const next = [user("hi"), { role: "assistant", content: "hello" }, user("again")];
  assert.equal(await outcome(await ask(runtime, next, [weather])), "200");
  assert.equal(frames(profileDir, "session/new").length, 2, "no third session");
  const last = frames(profileDir, "session/prompt").at(-1)?.params as JsonRecord;
  assert.deepEqual(last.prompt, [{ type: "text", text: "again" }]);
});

test("the same request sent twice at once is still refused as busy", async () => {
  const { profileDir, runtime } = fixture();
  const results = await Promise.all([
    ask(runtime, [user("one")], [weather]),
    ask(runtime, [user("one")], [weather]),
  ]);
  const outcomes = await Promise.all(results.map(outcome));
  assert.deepEqual(outcomes.sort(), ["200", "409 agy_acp_conversation_busy"]);
  assert.equal(frames(profileDir, "session/new").length, 1);
});

test("requests at once in one conversation are limited, and one agy process serves them", async () => {
  const { profileDir, runtime } = fixture();
  const results = await Promise.all(
    ["a", "b", "c", "d", "e", "f"].map((text) => ask(runtime, [user(text)], [weather]))
  );
  const outcomes = await Promise.all(results.map(outcome));
  assert.equal(outcomes.filter((value) => value === "200").length, 4);
  assert.equal(outcomes.filter((value) => value === "409 agy_acp_conversation_busy").length, 2);
  assert.equal(readFakeAgyLog(profileDir, "spawns.jsonl").length, 1);
  // The four are free again and are used again.
  assert.equal(await outcome(await ask(runtime, [user("g")], [weather])), "200");
  assert.equal(frames(profileDir, "session/new").length, 5);
});

test("a conversation is not evicted while its session is being set up", async () => {
  const { runtime } = fixture("normal", { maxConversations: 1 });
  const other = { ...scope, conversationId: "conv-2" };
  const [a, b] = await Promise.all([
    ask(runtime, [user("one")], [weather]),
    runtime.chat({
      scope: other,
      model,
      stream: false,
      body: { messages: [user("two")], tools: [calendar] },
    }),
  ]);
  assert.deepEqual([await outcome(a), await outcome(b)], ["200", "200"]);
});

// Found in review of huynle/OmniRoute#6.
test("a new message abandons the tool batch in its own history, not another request's", async () => {
  const { runtime } = fixture();
  const a = [user("please use tools: call the tool get_weather, a")];
  const b = [user("please use tools: call the tool get_calendar, b")];
  const [askedA, askedB] = await Promise.all([
    ask(runtime, a, [weather]),
    ask(runtime, b, [calendar]),
  ]);
  const callsA = await toolCalls(askedA);
  const callsB = await toolCalls(askedB);
  assert.deepEqual([callsA.length, callsB.length], [1, 1]);

  const interrupted = [...answered(b, callsB, "stopped"), user("do this instead")];
  assert.equal(await outcome(await ask(runtime, interrupted, [calendar])), "200");

  const done = await ask(runtime, answered(a, callsA, "sunny"), [weather]);
  assert.equal(await outcome(done), "200");
  assert.match(JSON.stringify(await done.json()), /sunny/);
  // B's batch is gone: a late result for it is refused.
  const late = await ask(runtime, answered(b, callsB, "late"), [calendar]);
  assert.match(await outcome(late), /^409 /);
});

test("a refused tool result does not switch off the duplicate check", async () => {
  const { profileDir, runtime } = fixture("slow");
  const abort = new AbortController();
  const running = ask(runtime, [user("one")], undefined, abort.signal);
  await waitForFakeAgyLog(profileDir, "frames.jsonl", (frame) => frame.method === "session/prompt");
  const stray = { id: "call_unknown", function: { name: "get_weather", arguments: "{}" } };
  const refused = await ask(runtime, answered([user("other")], [stray], "x"));
  assert.match(await outcome(refused), /^409 /);
  const again = ask(runtime, [user("one")], undefined, abort.signal);
  // The "slow" agy never answers: a duplicate that is let in would wait for ever.
  const timer = setTimeout(() => abort.abort(), 1_000);
  assert.equal(await outcome(await again), "409 agy_acp_conversation_busy");
  clearTimeout(timer);
  assert.equal(frames(profileDir, "session/prompt").length, 1);
  abort.abort();
  await running;
});
