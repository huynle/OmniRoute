// @ts-nocheck
// End to end through handleChatCore: an Antigravity connection on the opt-in agy-acp
// transport must reach the official agy process with the server-resolved conversation, so a
// follow-up reuses the same ACP session. Guards the chatCore -> executor wiring, which once
// referenced a variable that exists only on some release branches.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { createFakeAgyAcp, readFakeAgyLog } from "../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-chatcore-"));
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

async function ask(messages) {
  const body = { model: "gemini-4-neon-high", stream: false, messages };
  return handleChatCore({
    body: structuredClone(body),
    modelInfo: { provider: "antigravity", model: "gemini-4-neon-high", extendedContext: false },
    credentials: {
      connectionId: "agy-conn-1",
      providerSpecificData: { transport: "agy-acp" },
    },
    log: noopLog(),
    clientRawRequest: {
      endpoint: "/v1/chat/completions",
      body: structuredClone(body),
      headers: new Headers({ accept: "application/json" }),
    },
    connectionId: "agy-conn-1",
    conversationId: "conv-agy-1",
    apiKeyInfo: { id: "key-agy-1" },
  });
}

test("chatCore sends an agy-acp connection through agy and reuses its session per conversation", async () => {
  const first = await ask([{ role: "user", content: "hi" }]);
  assert.equal(first.success, true, JSON.stringify(first.error ?? first.status));
  const firstBody = await first.response.json();
  assert.equal(firstBody.choices[0].message.content, "hello");

  const second = await ask([
    { role: "user", content: "hi" },
    { role: "assistant", content: "hello" },
    { role: "user", content: "again" },
  ]);
  assert.equal(second.success, true, JSON.stringify(second.error ?? second.status));
  await second.response.text();

  // The runtime's agy child uses HOME=<profile>; the fake logs its frames there.
  const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), "agy-conn-1");
  const frames = readFakeAgyLog(profile, "frames.jsonl");
  assert.equal(frames.filter((frame) => frame.method === "session/new").length, 1);
  const prompts = frames.filter((frame) => frame.method === "session/prompt");
  assert.equal(prompts.length, 2);
  assert.deepEqual(prompts[1].params.prompt, [{ type: "text", text: "again" }]);
});
