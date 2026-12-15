// @ts-nocheck
// Prod 2026-12-15: /v1/messages clients send output_config.effort (or a thinking budget) to a
// combo pinned to antigravity/gemini-4-neon-high. chatCore translates it to reasoning_effort,
// and the agy bridge rejected every effort other than "high" with a 422. Both request shapes
// must reach agy, served by the tier in the model id, with the effort disclosed as ignored.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { createFakeAgyAcp, readFakeAgyLog } from "../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-effort-"));
process.env.DATA_DIR = path.join(root, "data");
fs.mkdirSync(process.env.DATA_DIR, { recursive: true });
const fake = createFakeAgyAcp(path.join(root, "fake"));
process.env.OMNIROUTE_AGY_ACP_BINARY = fake.binaryPath;

const core = await import("../../src/lib/db/core.ts");
const callLogs = await import("../../src/lib/usage/callLogs.ts");
const providers = await import("../../src/lib/db/providers.ts");
const { handleChatCore } = await import("../../open-sse/handlers/chatCore.ts");
const { agyAcpProfileDir, disposeAgyAcpRuntimes } =
  await import("../../open-sse/services/antigravityAgyAcpTransport.ts");
const agyConnection = await providers.createProviderConnection({
  provider: "antigravity",
  name: "agy ACP effort tier",
  isActive: true,
  testStatus: "active",
  providerSpecificData: { transport: "agy-acp" },
});
const AGY_CONNECTION_ID = String(agyConnection.id);
const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), AGY_CONNECTION_ID);

const noopLog = () => ({ debug() {}, info() {}, warn() {}, error() {} });

test.after(async () => {
  await disposeAgyAcpRuntimes();
  await callLogs.waitForCallLogSaves(10_000);
  core.resetDbInstance();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

let conversation = 0;
async function send(endpoint, body) {
  conversation += 1;
  const result = await handleChatCore({
    body: structuredClone(body),
    modelInfo: { provider: "antigravity", model: "gemini-4-neon-high", extendedContext: false },
    credentials: {
      connectionId: AGY_CONNECTION_ID,
      providerSpecificData: { transport: "agy-acp" },
    },
    log: noopLog(),
    clientRawRequest: {
      endpoint,
      body: structuredClone(body),
      headers: new Headers({ accept: "application/json" }),
    },
    connectionId: AGY_CONNECTION_ID,
    conversationId: `conv-effort-${conversation}`,
    apiKeyInfo: { id: "key-effort" },
  });
  const text = await result.response.text();
  return { status: result.response.status, text, headers: result.response.headers };
}

function lastModelSet() {
  return readFakeAgyLog(profile, "frames.jsonl")
    .filter((frame) => frame.method === "session/set_model")
    .at(-1)?.params?.modelId;
}

test("chat completions: gemini-4-neon-high with reasoning_effort medium is served", async () => {
  const reply = await send("/v1/chat/completions", {
    model: "gemini-4-neon-high",
    stream: false,
    reasoning_effort: "medium",
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(reply.status, 200, reply.text);
  assert.match(reply.headers.get("x-agy-acp-ignored-params") ?? "", /reasoning_effort/);
});

for (const [label, extra] of [
  ["output_config.effort medium", { output_config: { effort: "medium" } }],
  ["a low thinking budget", { thinking: { type: "enabled", budget_tokens: 512 } }],
  ["thinking disabled", { thinking: { type: "disabled" } }],
]) {
  test(`messages: gemini-4-neon-high with ${label} is served by the model's own tier`, async () => {
    const reply = await send("/v1/messages", {
      model: "gemini-4-neon-high",
      max_tokens: 1024,
      stream: false,
      messages: [{ role: "user", content: "hi" }],
      ...extra,
    });
    assert.equal(reply.status, 200, reply.text);
    assert.match(reply.text, /hello/);
    // The fake's session default is already gemini-4-neon-high; a different set_model would
    // mean the effort chose the tier.
    assert.ok([undefined, "gemini-4-neon-high"].includes(lastModelSet()), lastModelSet());
  });
}
