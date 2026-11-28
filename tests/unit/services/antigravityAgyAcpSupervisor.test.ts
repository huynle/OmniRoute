import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp, readFakeAgyLog, waitForFakeAgyLog } from "../../helpers/fakeAgyAcp.ts";

const { AgyAcpBridgeError, AgyAcpSupervisor } =
  await import("../../../open-sse/services/antigravityAgyAcpSupervisor.ts");

type Supervisor = InstanceType<typeof AgyAcpSupervisor>;

const supervisors = new Set<Supervisor>();
const roots: string[] = [];

test.afterEach(() => {
  for (const supervisor of supervisors) supervisor.dispose();
  supervisors.clear();
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

function fixture(
  scenario = "normal",
  timeouts: { startupTimeoutMs?: number; requestTimeoutMs?: number } = {}
) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-supervisor-"));
  roots.push(root);
  const fake = createFakeAgyAcp(root, scenario);
  const supervisor = new AgyAcpSupervisor({
    ...fake,
    cwd: root,
    startupTimeoutMs: timeouts.startupTimeoutMs ?? 2_000,
    requestTimeoutMs: timeouts.requestTimeoutMs ?? 2_000,
    logPollIntervalMs: 20,
  });
  supervisors.add(supervisor);
  return { root, ...fake, supervisor };
}

async function expectBridgeError(
  promise: Promise<unknown>,
  code: string,
  status: number
): Promise<InstanceType<typeof AgyAcpBridgeError>> {
  try {
    await promise;
  } catch (error) {
    assert.ok(error instanceof AgyAcpBridgeError);
    assert.equal(error.code, code);
    assert.equal(error.status, status);
    return error;
  }
  assert.fail(`Expected ${code}`);
}

test("initializes official agy ACP with sandboxed profile flags", async () => {
  const { profileDir, supervisor } = fixture();

  const handshake = await supervisor.start();

  assert.equal(handshake.protocolVersion, 1);
  assert.deepEqual(handshake.agentInfo, {
    name: "Fake Antigravity ACP",
    version: "1.5.18-test",
  });
  assert.equal(handshake.agentCapabilities.promptCapabilities.image, true);
  assert.equal(supervisor.generation, 1);
  assert.equal(supervisor.isRunning, true);
  assert.deepEqual(readFakeAgyLog(profileDir, "spawns.jsonl")[0]?.args, [
    "acp",
    "--stdio",
    "--sandbox",
    "--include-default-customizations=false",
  ]);
});

test("does not identify OmniRoute to agy: no clientInfo, and telemetry as official agy", async () => {
  // Live capture (2026-11-28): agy folds ACP clientInfo into its Google user agent as
  // host_path=<name>/<version>, and --disable-telemetry adds datacollection_opt_in=false.
  const { profileDir, supervisor } = fixture();
  await supervisor.start();
  const initialize = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "initialize"
  );
  assert.equal("clientInfo" in ((initialize?.params as Record<string, unknown>) ?? {}), false);
  const [spawned] = readFakeAgyLog(profileDir, "spawns.jsonl");
  assert.equal((spawned.args as string[]).includes("--disable-telemetry"), false);
});

test("creates a session, discovers models, and selects a requested model", async () => {
  const { profileDir, supervisor } = fixture();

  const session = await supervisor.createSession({ mcpServers: [] });
  await supervisor.setModel(session.sessionId, "claude-sonnet-4-6");

  assert.equal(session.sessionId, "session-1");
  assert.equal(session.currentModelId, "gemini-4-neon-high");
  assert.deepEqual(
    session.availableModels.map((model) => model.modelId),
    [
      "gemini-4-neon-high",
      "gemini-4-neon-low",
      "gemini-4-argon-medium",
      "gemini-4-argon-high",
      "claude-sonnet-4-6",
    ]
  );
  const setModel = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "session/set_model"
  );
  assert.deepEqual(setModel?.params, {
    sessionId: "session-1",
    modelId: "claude-sonnet-4-6",
  });
});

test("loads a persisted ACP session into a new process generation", async () => {
  const { profileDir, supervisor } = fixture();

  const loaded = await supervisor.loadSession("persisted-session", {
    mcpServers: [],
  });

  assert.equal(loaded.sessionId, "persisted-session");
  const load = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "session/load"
  );
  assert.deepEqual(load?.params, {
    sessionId: "persisted-session",
    cwd: path.dirname(profileDir),
    mcpServers: [],
  });
});

test("appends trusted instructions through the official Antigravity ACP metadata", async () => {
  const { profileDir, supervisor } = fixture();

  await supervisor.createSession({
    systemPromptAppend: "Follow the caller's formatting policy.",
  });

  const created = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "session/new"
  );
  assert.deepEqual((created?.params as Record<string, unknown>)._meta, {
    antigravity: {
      systemPrompt: { append: "Follow the caller's formatting policy." },
    },
  });
});

test("streams session updates and returns stop reason with usage", async () => {
  const { supervisor } = fixture();
  const session = await supervisor.createSession();
  const updates: Array<Record<string, unknown>> = [];

  const result = await supervisor.prompt(session.sessionId, [{ type: "text", text: "hello" }], {
    onUpdate: (update) => updates.push(update),
  });

  assert.equal(result.stopReason, "end_turn");
  assert.deepEqual(result.usage, { inputTokens: 5, outputTokens: 1, totalTokens: 6 });
  assert.deepEqual(updates, [
    {
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "hello" },
    },
  ]);
});

test("cancels the ACP session promptly when the client aborts", async () => {
  const { profileDir, supervisor } = fixture("slow");
  const session = await supervisor.createSession();
  const controller = new AbortController();
  const pending = supervisor.prompt(session.sessionId, [{ type: "text", text: "wait" }], {
    signal: controller.signal,
  });
  await waitForFakeAgyLog(profileDir, "frames.jsonl", (frame) => frame.method === "session/prompt");

  controller.abort();

  await expectBridgeError(pending, "agy_acp_cancelled", 499);
  await waitForFakeAgyLog(profileDir, "frames.jsonl", (frame) => frame.method === "session/cancel");
});

test("rejects a crashed process and starts a new generation on the next request", async () => {
  const { profileDir, supervisor } = fixture("crash-once");
  const firstSession = await supervisor.createSession();

  await expectBridgeError(
    supervisor.prompt(firstSession.sessionId, [{ type: "text", text: "crash" }]),
    "agy_acp_process_exited",
    502
  );

  const secondSession = await supervisor.createSession();
  const recovered = await supervisor.prompt(secondSession.sessionId, [
    { type: "text", text: "recover" },
  ]);
  assert.equal(recovered.stopReason, "end_turn");
  assert.equal(supervisor.generation, 2);
  assert.equal(readFakeAgyLog(profileDir, "spawns.jsonl").length, 2);
});

test("projects ACP RPC failures through a stable sanitized local error", async () => {
  const { root, supervisor } = fixture("rpc-error");

  const error = await expectBridgeError(supervisor.createSession(), "agy_acp_rpc_error", 502);

  assert.equal(error.message, "Antigravity ACP request failed");
  assert.doesNotMatch(error.message, /private-token-123|alice|secret stack/);
  assert.doesNotMatch(error.message, new RegExp(root.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
});

test("times out initialization with a typed local error", async () => {
  const { supervisor } = fixture("startup-timeout", { startupTimeoutMs: 25 });

  await expectBridgeError(supervisor.start(), "agy_acp_startup_timeout", 504);
  assert.equal(supervisor.isRunning, false);
});

test("rejects permission requests when no turn handler approves them", async () => {
  const { profileDir, supervisor } = fixture("permission");
  const session = await supervisor.createSession();
  const chunks: string[] = [];
  await supervisor.prompt(session.sessionId, [{ type: "text", text: "go" }], {
    onUpdate: (update) => {
      const content = update.content as { text?: string } | undefined;
      if (content?.text) chunks.push(content.text);
    },
  });
  assert.deepEqual(chunks, ["denied"]);
  const [reply] = readFakeAgyLog(profileDir, "permissions.jsonl");
  assert.deepEqual(reply.result, {
    outcome: { outcome: "selected", optionId: "reject-once-id" },
  });
});

test("approves only once when the turn handler accepts the requested tool call", async () => {
  const { profileDir, supervisor } = fixture("permission");
  const session = await supervisor.createSession();
  const seen: unknown[] = [];
  const chunks: string[] = [];
  await supervisor.prompt(session.sessionId, [{ type: "text", text: "go" }], {
    onPermission: async (toolCall) => {
      seen.push(toolCall.rawInput);
      return true;
    },
    onUpdate: (update) => {
      const content = update.content as { text?: string } | undefined;
      if (content?.text) chunks.push(content.text);
    },
  });
  assert.deepEqual(seen, [{ calls: [{ name: "get_weather", arguments: { city: "Austin" } }] }]);
  assert.deepEqual(chunks, ["allowed"]);
  const [reply] = readFakeAgyLog(profileDir, "permissions.jsonl");
  assert.deepEqual(reply.result, {
    outcome: { outcome: "selected", optionId: "allow-once-id" },
  });
});

test("rejects a permission when the turn handler throws", async () => {
  const { profileDir, supervisor } = fixture("permission");
  const session = await supervisor.createSession();
  await supervisor.prompt(session.sessionId, [{ type: "text", text: "go" }], {
    onPermission: () => {
      throw new Error("boom");
    },
  });
  const [reply] = readFakeAgyLog(profileDir, "permissions.jsonl");
  assert.deepEqual(reply.result, {
    outcome: { outcome: "selected", optionId: "reject-once-id" },
  });
});

test("selects the official Google login before creating sessions", async () => {
  const { profileDir, supervisor } = fixture();
  await supervisor.createSession();
  const methods = readFakeAgyLog(profileDir, "frames.jsonl").map((frame) => frame.method);
  assert.deepEqual(methods.slice(0, 3), ["initialize", "authenticate", "session/new"]);
  const auth = readFakeAgyLog(profileDir, "frames.jsonl").find(
    (frame) => frame.method === "authenticate"
  );
  assert.deepEqual(auth?.params, { methodId: "oauth-personal" });
});

test("reports a profile without an operator login as a typed login-required error", async () => {
  const { supervisor } = fixture("login-required");
  await assert.rejects(
    supervisor.start(),
    (error: unknown) =>
      error instanceof AgyAcpBridgeError &&
      error.code === "agy_acp_login_required" &&
      !/Authentication required/.test(error.message)
  );
  assert.equal(supervisor.isRunning, false);
});

test("reports agy's silent 429 retries from its own log to retry listeners", async () => {
  const { supervisor } = fixture("quota-429", { requestTimeoutMs: 5_000 });
  const session = await supervisor.createSession();
  const retries: Array<Record<string, unknown>> = [];
  const unsubscribe = supervisor.onUpstreamRetry((retry) => retries.push(retry));
  const controller = new AbortController();
  const prompt = supervisor.prompt(session.sessionId, [{ type: "text", text: "hi" }], {
    signal: controller.signal,
  });
  prompt.catch(() => {});
  const deadline = Date.now() + 4_000;
  while (retries.length < 2 && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  controller.abort();
  unsubscribe();
  assert.deepEqual(retries.slice(0, 2), [
    { chain: "17366", attempt: 1, httpStatus: 429, reason: "ResourceExhausted" },
    { chain: "17366", attempt: 2, httpStatus: 429, reason: "ResourceExhausted" },
  ]);
  await expectBridgeError(prompt, "agy_acp_cancelled", 499);
});
