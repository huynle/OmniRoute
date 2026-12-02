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
const callLogs = await import("../../src/lib/usage/callLogs.ts");
const providers = await import("../../src/lib/db/providers.ts");
const { handleChatCore } = await import("../../open-sse/handlers/chatCore.ts");
const { handleComboChat } = await import("../../open-sse/services/combo.ts");
const { agyAcpProfileDir, disposeAgyAcpRuntimes } =
  await import("../../open-sse/services/antigravityAgyAcpTransport.ts");
const agyConnection = await providers.createProviderConnection({
  provider: "antigravity",
  name: "agy ACP chatCore e2e",
  isActive: true,
  testStatus: "active",
  providerSpecificData: { transport: "agy-acp" },
});
const AGY_CONNECTION_ID = String(agyConnection.id);

const noopLog = () => ({ debug() {}, info() {}, warn() {}, error() {} });

test.after(async () => {
  await disposeAgyAcpRuntimes();
  await callLogs.waitForCallLogSaves(10_000);
  core.resetDbInstance();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
});

async function ask(messages) {
  const body = { model: "gemini-4-neon-high", stream: false, messages };
  return handleChatCore({
    body: structuredClone(body),
    modelInfo: { provider: "antigravity", model: "gemini-4-neon-high", extendedContext: false },
    credentials: {
      connectionId: AGY_CONNECTION_ID,
      providerSpecificData: { transport: "agy-acp" },
    },
    log: noopLog(),
    clientRawRequest: {
      endpoint: "/v1/chat/completions",
      body: structuredClone(body),
      headers: new Headers({ accept: "application/json" }),
    },
    connectionId: AGY_CONNECTION_ID,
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
  const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), AGY_CONNECTION_ID);
  const frames = readFakeAgyLog(profile, "frames.jsonl");
  assert.equal(frames.filter((frame) => frame.method === "session/new").length, 1);
  const prompts = frames.filter((frame) => frame.method === "session/prompt");
  assert.equal(prompts.length, 2);
  assert.deepEqual(prompts[1].params.prompt, [{ type: "text", text: "again" }]);
});

test("combo ownership returns tool results to the same paused agy ACP prompt", async () => {
  const profile = agyAcpProfileDir(path.join(process.env.DATA_DIR, "agy-acp"), AGY_CONNECTION_ID);
  fs.mkdirSync(profile, { recursive: true });
  fs.writeFileSync(
    path.join(profile, "tool-plan.json"),
    JSON.stringify({
      calls: [{ name: "lookup_code", arguments: { key: "fresh-neon" } }],
    })
  );
  const initialPromptCount = readFakeAgyLog(profile, "frames.jsonl").filter(
    (frame) => frame.method === "session/prompt"
  ).length;
  const tools = [
    {
      type: "function",
      function: {
        name: "lookup_code",
        description: "Mandatory lookup",
        parameters: {
          type: "object",
          properties: { key: { type: "string" } },
          required: ["key"],
        },
      },
    },
  ];
  const firstBody = {
    model: "team-coding",
    stream: false,
    messages: [{ role: "user", content: "use tools please" }],
    tools,
  };
  const attempts = [];
  const dispatch = async (body, model) => {
    attempts.push(model);
    if (!model.startsWith("antigravity/")) {
      return Response.json({
        choices: [{ message: { role: "assistant", content: "wrong fallback" } }],
      });
    }
    const result = await handleChatCore({
      body: { ...structuredClone(body), model: "gemini-4-neon-high" },
      modelInfo: {
        provider: "antigravity",
        model: "gemini-4-neon-high",
        extendedContext: false,
      },
      credentials: {
        connectionId: AGY_CONNECTION_ID,
        providerSpecificData: { transport: "agy-acp" },
      },
      log: noopLog(),
      clientRawRequest: {
        endpoint: "/v1/chat/completions",
        body: structuredClone(body),
        headers: new Headers({ accept: "application/json" }),
      },
      connectionId: AGY_CONNECTION_ID,
      conversationId: "conv-agy-tools",
      apiKeyInfo: { id: "key-agy-tools" },
    });
    assert.equal(result.success, true, JSON.stringify(result.error ?? result.status));
    result.response.headers.set("X-OmniRoute-Selected-Connection-Id", AGY_CONNECTION_ID);
    return result.response;
  };
  const baseOptions = {
    handleSingleModel: dispatch,
    isModelAvailable: async () => true,
    log: noopLog(),
    continuationScope: { ownerId: "key-agy-tools", conversationId: "conv-agy-tools" },
  };
  const first = await handleComboChat({
    ...baseOptions,
    body: firstBody,
    combo: {
      name: "team-coding-agy-tools",
      strategy: "priority",
      models: [
        {
          kind: "model",
          model: "antigravity/gemini-4-neon-high",
          providerId: "antigravity",
          connectionId: AGY_CONNECTION_ID,
        },
      ],
    },
  });
  const firstJson = await first.json();
  const toolCall = firstJson.choices[0].message.tool_calls[0];

  attempts.length = 0;
  const second = await handleComboChat({
    ...baseOptions,
    body: {
      ...firstBody,
      messages: [
        ...firstBody.messages,
        { role: "assistant", content: null, tool_calls: [toolCall] },
        { role: "tool", tool_call_id: toolCall.id, content: "code-verified" },
      ],
    },
    combo: {
      name: "team-coding-agy-tools",
      strategy: "priority",
      models: [
        {
          kind: "model",
          model: "cx/gpt-5.6-sol-medium",
          providerId: "codex",
          connectionId: "cx-connection",
        },
        {
          kind: "model",
          model: "antigravity/gemini-4-neon-high",
          providerId: "antigravity",
          connectionId: AGY_CONNECTION_ID,
        },
      ],
    },
  });
  assert.equal(second.status, 200);
  assert.match(await second.text(), /tool results: /);
  assert.deepEqual(attempts, ["antigravity/gemini-4-neon-high"]);
  assert.equal(
    readFakeAgyLog(profile, "frames.jsonl").filter((frame) => frame.method === "session/prompt")
      .length,
    initialPromptCount + 1,
    "the continuation stays inside the original ACP prompt"
  );
});
