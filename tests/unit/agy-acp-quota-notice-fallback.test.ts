// @ts-nocheck
// 2026-12-19 regression: with its daily quota spent, agy answered "\u26a0 Individual quota reached.
// ... Resets in 23h" as normal message text, OmniRoute streamed it as a 200 answer, and the
// team-coding combo never fell back. Such a turn must fail before any byte so the combo moves on.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { createFakeAgyAcp } from "../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-quota-notice-"));
process.env.DATA_DIR = path.join(root, "data");
fs.mkdirSync(process.env.DATA_DIR, { recursive: true });
const fake = createFakeAgyAcp(path.join(root, "fake"), "quota-notice");
process.env.OMNIROUTE_AGY_ACP_BINARY = fake.binaryPath;

const core = await import("../../src/lib/db/core.ts");
const callLogs = await import("../../src/lib/usage/callLogs.ts");
const providers = await import("../../src/lib/db/providers.ts");
const { handleChatCore } = await import("../../open-sse/handlers/chatCore.ts");
const { handleComboChat } = await import("../../open-sse/services/combo.ts");
const { agyAcpProfileDir, disposeAgyAcpRuntimes } =
  await import("../../open-sse/services/antigravityAgyAcpTransport.ts");
const agyConnection = await providers.createProviderConnection({
  provider: "antigravity",
  name: "agy ACP quota notice",
  isActive: true,
  testStatus: "active",
  providerSpecificData: { transport: "agy-acp" },
});
const AGY_CONNECTION_ID = String(agyConnection.id);
// The runtime's agy child reads its scenario from HOME=<profile>.
const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), AGY_CONNECTION_ID);
fs.mkdirSync(profile, { recursive: true });
fs.writeFileSync(path.join(profile, "scenario"), "quota-notice");

const noopLog = () => ({ debug() {}, info() {}, warn() {}, error() {} });

test.after(async () => {
  await disposeAgyAcpRuntimes();
  await callLogs.waitForCallLogSaves(10_000);
  core.resetDbInstance();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

function viaChatCore(body, conversationId) {
  return handleChatCore({
    body: { ...structuredClone(body), model: "gemini-4-neon-high" },
    modelInfo: { provider: "antigravity", model: "gemini-4-neon-high", extendedContext: false },
    credentials: {
      connectionId: AGY_CONNECTION_ID,
      providerSpecificData: { transport: "agy-acp" },
    },
    log: noopLog(),
    clientRawRequest: {
      endpoint: "/v1/messages",
      body: structuredClone(body),
      headers: new Headers({ accept: body.stream ? "text/event-stream" : "application/json" }),
    },
    connectionId: AGY_CONNECTION_ID,
    conversationId,
    apiKeyInfo: { id: "key-quota-notice" },
  });
}

test("a streaming combo falls back when agy answers with its quota notice", async () => {
  const body = {
    model: "team-coding",
    max_tokens: 1024,
    stream: true,
    thinking: { type: "adaptive" },
    messages: [{ role: "user", content: "hi" }],
  };
  const attempts = [];
  let gateSawThinking = false;
  const result = await handleComboChat({
    body: structuredClone(body),
    combo: {
      name: "quota-notice-fallback",
      strategy: "priority",
      models: ["antigravity/gemini-4-neon-high", "cx/gpt-5.6-sol-medium"],
    },
    handleSingleModel: async (stepBody, model) => {
      attempts.push(model);
      if (!model.startsWith("antigravity/")) {
        const events = [
          [
            "message_start",
            {
              type: "message_start",
              message: {
                id: "msg_fb",
                type: "message",
                role: "assistant",
                model,
                content: [],
                stop_reason: null,
                usage: { input_tokens: 1, output_tokens: 0 },
              },
            },
          ],
          [
            "content_block_start",
            { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
          ],
          [
            "content_block_delta",
            {
              type: "content_block_delta",
              index: 0,
              delta: { type: "text_delta", text: "FALLBACK_OK" },
            },
          ],
          ["content_block_stop", { type: "content_block_stop", index: 0 }],
          [
            "message_delta",
            {
              type: "message_delta",
              delta: { stop_reason: "end_turn" },
              usage: { output_tokens: 1 },
            },
          ],
          ["message_stop", { type: "message_stop" }],
        ];
        return new Response(
          events
            .map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
            .join(""),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      const single = await viaChatCore(stepBody, "conv-quota-combo");
      return single.response;
    },
    isModelAvailable: async () => true,
    log: {
      ...noopLog(),
      info: (_tag, message) => {
        if (String(message).includes("first-output gate: upstream thinking"))
          gateSawThinking = true;
      },
    },
    sourceFormat: "claude",
    endpointPath: "/v1/messages",
  });
  assert.equal(result.status, 200);
  const text = await result.text();
  assert.match(text, /FALLBACK_OK/);
  assert.doesNotMatch(text, /Individual quota reached/);
  // A 429 is retried once on the same target (combo maxRetries default 1), then the combo moves on.
  assert.deepEqual(attempts, [
    "antigravity/gemini-4-neon-high",
    "antigravity/gemini-4-neon-high",
    "cx/gpt-5.6-sol-medium",
  ]);
  assert.equal(gateSawThinking, false);
});

test("a streamed request through chatCore returns the quota notice as an error, not an answer", async () => {
  const body = {
    model: "gemini-4-neon-high",
    max_tokens: 1024,
    stream: true,
    messages: [{ role: "user", content: "hi again" }],
  };
  const single = await viaChatCore(body, "conv-quota-stream");
  const text = await single.response.text();
  assert.equal(single.response.status, 429, text);
  assert.match(text, /agy_acp_quota_exhausted|quota is exhausted/);
  assert.doesNotMatch(text, /Individual quota reached/);
});
