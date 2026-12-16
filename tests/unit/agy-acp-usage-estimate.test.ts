// @ts-nocheck
// Official agy often finishes a prompt without a usage block, so OmniRoute estimates the
// prompt itself. The estimate must cover the conversation the client sent, not only the
// declared tools: a constant tools-only figure hid ~370K-token Neon sessions as ~2.3K and
// kept clients (OpenCode) from ever auto-compacting.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { createFakeAgyAcp } from "../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-usage-"));
process.env.DATA_DIR = path.join(root, "data");
fs.mkdirSync(process.env.DATA_DIR, { recursive: true });
const fake = createFakeAgyAcp(path.join(root, "fake"));
process.env.OMNIROUTE_AGY_ACP_BINARY = fake.binaryPath;

const core = await import("../../src/lib/db/core.ts");
const { handleChatCore } = await import("../../open-sse/handlers/chatCore.ts");
const { agyAcpProfileDir, disposeAgyAcpRuntimes } =
  await import("../../open-sse/services/antigravityAgyAcpTransport.ts");

const noopLog = () => ({ debug() {}, info() {}, warn() {}, error() {} });

test.after(async () => {
  await disposeAgyAcpRuntimes();
  core.resetDbInstance();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

const TOOLS = Array.from({ length: 11 }, (_, index) => ({
  type: "function",
  function: {
    name: `tool_${index}`,
    description: `Tool number ${index} that does a useful thing for the agent.`,
    parameters: {
      type: "object",
      properties: { path: { type: "string", description: "A file path" } },
      required: ["path"],
    },
  },
}));

const PARAGRAPH =
  "The quick brown fox jumps over the lazy dog while the agent reads another source file " +
  "and explains what each function does, line by line, before proposing a careful change. ";

function conversation(turns) {
  const messages = [{ role: "system", content: "You are a coding agent." }];
  for (let index = 0; index < turns; index += 1) {
    messages.push({ role: "user", content: `${PARAGRAPH.repeat(4)} (turn ${index})` });
    messages.push({ role: "assistant", content: `${PARAGRAPH.repeat(4)} (reply ${index})` });
  }
  messages.push({ role: "user", content: "hi" });
  return messages;
}

function useScenario(connectionId, scenario) {
  const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), connectionId);
  fs.mkdirSync(profile, { recursive: true });
  fs.writeFileSync(path.join(profile, "scenario"), scenario);
}

async function ask({ connectionId, stream, messages }) {
  const body = { model: "gemini-4-neon-high", stream, messages, tools: TOOLS };
  if (stream) body.stream_options = { include_usage: true };
  const result = await handleChatCore({
    body: structuredClone(body),
    modelInfo: { provider: "antigravity", model: "gemini-4-neon-high", extendedContext: false },
    credentials: { connectionId, providerSpecificData: { transport: "agy-acp" } },
    log: noopLog(),
    clientRawRequest: {
      endpoint: "/v1/chat/completions",
      body: structuredClone(body),
      headers: new Headers({ accept: stream ? "text/event-stream" : "application/json" }),
    },
    connectionId,
    conversationId: `conv-${connectionId}-${messages.length}-${stream}`,
    apiKeyInfo: { id: "key-agy-usage" },
  });
  assert.equal(result.success, true, JSON.stringify(result.error ?? result.status));
  if (!stream) return (await result.response.json()).usage;
  const text = await result.response.text();
  const usages = text
    .split("\n")
    .filter((line) => line.startsWith("data: ") && line !== "data: [DONE]")
    .map((line) => JSON.parse(line.slice(6)))
    .map((chunk) => chunk.usage)
    .filter(Boolean);
  return usages.at(-1);
}

for (const stream of [false, true]) {
  const label = stream ? "streaming" : "non-streaming";

  test(`${label}: estimated prompt_tokens scale with the conversation when agy reports no usage`, async () => {
    const connectionId = `agy-usage-none-${label}`;
    useScenario(connectionId, "no-usage");
    const small = await ask({ connectionId, stream, messages: conversation(1) });
    const large = await ask({ connectionId, stream, messages: conversation(200) });
    assert.ok(small?.prompt_tokens > 0, `small usage: ${JSON.stringify(small)}`);
    assert.ok(large?.prompt_tokens > 0, `large usage: ${JSON.stringify(large)}`);
    // 400 messages of ~4 paragraphs each is well over 50K tokens of text.
    assert.ok(
      large.prompt_tokens > 50_000,
      `large conversation estimated at only ${large.prompt_tokens} prompt tokens`
    );
    assert.ok(
      large.prompt_tokens > small.prompt_tokens * 20,
      `prompt_tokens did not scale: small=${small.prompt_tokens} large=${large.prompt_tokens}`
    );
  });
}

test("agy-reported usage still wins over the estimate when present", async () => {
  const connectionId = "agy-usage-real";
  useScenario(connectionId, "normal");
  // The fake reports inputTokens 5 / outputTokens 1: plausible for a one-word prompt.
  const usage = await ask({
    connectionId,
    stream: false,
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(usage?.prompt_tokens, 5, JSON.stringify(usage));
  assert.equal(usage?.completion_tokens, 1, JSON.stringify(usage));
});

for (const stream of [false, true]) {
  const label = stream ? "streaming" : "non-streaming";

  test(`${label}: large agy-reported usage for a large conversation is kept, not re-estimated`, async () => {
    const connectionId = `agy-usage-large-${label}`;
    useScenario(connectionId, "large-usage");
    const usage = await ask({ connectionId, stream, messages: conversation(200) });
    // agy: inputTokens 100000 + cachedReadTokens 20000 => prompt_tokens 120000.
    assert.equal(usage?.prompt_tokens, 120_000, JSON.stringify(usage));
    assert.equal(usage?.prompt_tokens_details?.cached_tokens, 20_000, JSON.stringify(usage));
  });
}

// agy's final usage sums every internal model call of a prompt (a 548K-token context was
// reported as 1.48M on 2026-12-16, and OpenCode compacted in a loop). prompt_tokens must be the
// context actually sent, which agy reports per call in usage_update.
for (const stream of [false, true]) {
  const label = stream ? "streaming" : "non-streaming";

  test(`${label}: prompt_tokens is the largest context agy sent, not its summed calls`, async () => {
    const connectionId = `agy-usage-context-${label}`;
    useScenario(connectionId, "context-usage");
    const usage = await ask({ connectionId, stream, messages: conversation(200) });
    assert.equal(usage?.prompt_tokens, 50_000, JSON.stringify(usage));
    // Cached share of the summed calls (90K of 120K) applied to the real prompt.
    assert.equal(usage?.prompt_tokens_details?.cached_tokens, 37_500, JSON.stringify(usage));
    assert.equal(usage?.completion_tokens, 7, JSON.stringify(usage));
    assert.equal(usage?.total_tokens, 50_007, JSON.stringify(usage));
  });
}

async function askClaude({ connectionId, stream }) {
  const body = {
    model: "gemini-4-neon-high",
    max_tokens: 1024,
    stream,
    system: "You are a coding agent.",
    messages: conversation(200).filter((message) => message.role !== "system"),
  };
  const result = await handleChatCore({
    body: structuredClone(body),
    modelInfo: { provider: "antigravity", model: "gemini-4-neon-high", extendedContext: false },
    credentials: { connectionId, providerSpecificData: { transport: "agy-acp" } },
    log: noopLog(),
    clientRawRequest: {
      endpoint: "/v1/messages",
      body: structuredClone(body),
      headers: new Headers({ accept: stream ? "text/event-stream" : "application/json" }),
    },
    connectionId,
    conversationId: `conv-${connectionId}-claude-${stream}`,
    apiKeyInfo: { id: "key-agy-usage" },
  });
  assert.equal(result.success, true, JSON.stringify(result.error ?? result.status));
  if (!stream) return (await result.response.json()).usage;
  const usage = {};
  for (const line of (await result.response.text()).split("\n")) {
    if (!line.startsWith("data: ")) continue;
    const event = JSON.parse(line.slice(6));
    Object.assign(usage, event.message?.usage ?? {}, event.usage ?? {});
  }
  return usage;
}

for (const stream of [false, true]) {
  const label = stream ? "streaming" : "non-streaming";

  test(`${label} /v1/messages: input tokens are the context agy sent, not its summed calls`, async () => {
    const connectionId = `agy-usage-context-claude-${label}`;
    useScenario(connectionId, "context-usage");
    const usage = await askClaude({ connectionId, stream });
    const input =
      (usage?.input_tokens ?? 0) +
      (usage?.cache_read_input_tokens ?? 0) +
      (usage?.cache_creation_input_tokens ?? 0);
    assert.equal(input, 50_000, JSON.stringify(usage));
    assert.equal(usage?.output_tokens, 7, JSON.stringify(usage));
  });
}
