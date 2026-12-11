// @ts-nocheck
// 2026-12-11 regression: agy ended a turn with only a thought (its tool attempt had been denied),
// OmniRoute answered 200 end_turn with no content, and the combo counted it a success. Through
// handleChatCore and the combo, such a turn must fall back (no bytes sent yet) or, once
// reasoning has streamed, end the client stream with an explicit error instead of end_turn.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { createFakeAgyAcp } from "../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-empty-turn-"));
process.env.DATA_DIR = path.join(root, "data");
fs.mkdirSync(process.env.DATA_DIR, { recursive: true });
const fake = createFakeAgyAcp(path.join(root, "fake"), "reasoning-only");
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
  name: "agy ACP empty turn",
  isActive: true,
  testStatus: "active",
  providerSpecificData: { transport: "agy-acp" },
});
const AGY_CONNECTION_ID = String(agyConnection.id);
// The runtime's agy child reads its scenario from HOME=<profile>.
const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), AGY_CONNECTION_ID);
fs.mkdirSync(profile, { recursive: true });
fs.writeFileSync(path.join(profile, "scenario"), "reasoning-only");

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
    apiKeyInfo: { id: "key-empty-turn" },
  });
}

test("a streaming combo falls back when the agy step ends with reasoning only", async () => {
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
      name: "empty-turn-fallback",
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
      const single = await viaChatCore(stepBody, "conv-empty-combo");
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
  // The reasoning was held with the headers, so the failure came before any byte: no retry of
  // the agy step, no thinking passed the first-output gate, straight to the next target.
  assert.deepEqual(attempts, ["antigravity/gemini-4-neon-high", "cx/gpt-5.6-sol-medium"]);
  assert.equal(gateSawThinking, false);
});

test("a streamed request through chatCore never relays the empty turn as end_turn", async () => {
  const body = {
    model: "gemini-4-neon-high",
    max_tokens: 1024,
    stream: true,
    thinking: { type: "adaptive" },
    messages: [{ role: "user", content: "hi again" }],
  };
  const single = await viaChatCore(body, "conv-empty-stream");
  const text = await single.response.text();
  assert.notEqual(single.response.status, 200, text);
  assert.match(text, /Antigravity ACP turn ended without a response/);
  assert.doesNotMatch(text, /end_turn/);
});
