import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { createFakeAgyAcp } from "../../helpers/fakeAgyAcp.ts";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "agy-acp-transport-"));
const dataDir = path.join(root, "data");
fs.mkdirSync(dataDir, { recursive: true });
const previousDataDir = process.env.DATA_DIR;
const previousBinary = process.env.OMNIROUTE_AGY_ACP_BINARY;
process.env.DATA_DIR = dataDir;

const transport = await import("../../../open-sse/services/antigravityAgyAcpTransport.ts");
const { getTargetFormat } = await import("../../../open-sse/services/provider.ts");
const { AntigravityExecutor } = await import("../../../open-sse/executors/antigravity.ts");
const { AgyAcpBridgeError } =
  await import("../../../open-sse/services/antigravityAgyAcpSupervisor.ts");

test.after(async () => {
  await transport.disposeAgyAcpRuntimes();
  if (previousDataDir === undefined) delete process.env.DATA_DIR;
  else process.env.DATA_DIR = previousDataDir;
  if (previousBinary === undefined) delete process.env.OMNIROUTE_AGY_ACP_BINARY;
  else process.env.OMNIROUTE_AGY_ACP_BINARY = previousBinary;
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
});

test("recognizes only the explicit agy-acp transport", () => {
  assert.equal(transport.isAgyAcpTransport({ transport: "agy-acp" }), true);
  for (const value of [null, undefined, {}, { transport: "direct" }, "agy-acp", ["agy-acp"]]) {
    assert.equal(transport.isAgyAcpTransport(value), false);
  }
});

test("routes only opted-in Antigravity connections to the OpenAI wire format", () => {
  assert.equal(getTargetFormat("antigravity", { transport: "agy-acp" }), "openai");
  assert.notEqual(getTargetFormat("antigravity", {}), "openai");
  assert.equal(
    getTargetFormat("antigravity", {}),
    getTargetFormat("antigravity", { transport: "direct" })
  );
  // Another provider cannot borrow the flag.
  assert.equal(getTargetFormat("gemini", { transport: "agy-acp" }), getTargetFormat("gemini", {}));
});

test("takes the agy executable only from an absolute, executable operator path", () => {
  const expectCode = (env: NodeJS.ProcessEnv, code: string) =>
    assert.throws(
      () => transport.resolveAgyAcpTransportConfig(env),
      (error: unknown) => error instanceof AgyAcpBridgeError && error.code === code
    );
  expectCode({}, "agy_acp_binary_not_configured");
  expectCode({ OMNIROUTE_AGY_ACP_BINARY: "agy" }, "agy_acp_binary_not_configured");
  expectCode({ OMNIROUTE_AGY_ACP_BINARY: path.join(root, "missing") }, "agy_acp_binary_missing");
  const notExecutable = path.join(root, "not-executable");
  fs.writeFileSync(notExecutable, "x", { mode: 0o644 });
  expectCode({ OMNIROUTE_AGY_ACP_BINARY: notExecutable }, "agy_acp_binary_missing");
});

test("derives profile directories without embedding the connection id", () => {
  const dir = transport.agyAcpProfileDir("/data/agy-acp", "../../etc/conn-secret");
  assert.equal(path.dirname(dir), "/data/agy-acp");
  assert.doesNotMatch(dir, /conn-secret|\.\./);
  assert.equal(dir, transport.agyAcpProfileDir("/data/agy-acp", "../../etc/conn-secret"));
});

test("the Antigravity executor dispatches an agy-acp connection to the official agy process", async () => {
  const fake = createFakeAgyAcp(path.join(root, "fake"));
  process.env.OMNIROUTE_AGY_ACP_BINARY = fake.binaryPath;
  const executor = new AntigravityExecutor();
  const result = await executor.execute({
    model: "gemini-4-neon-high",
    stream: false,
    body: { model: "gemini-4-neon-high", messages: [{ role: "user", content: "hi" }] },
    credentials: {
      connectionId: "conn-agy-1",
      providerSpecificData: { transport: "agy-acp" },
    },
    conversation: { ownerId: "key-1", conversationId: "conv-1" },
  } as never);
  assert.equal(result.url, "agy-acp://stdio");
  assert.equal(result.response.status, 200);
  const body = (await result.response.json()) as {
    choices: Array<{ message: { content: string } }>;
  };
  assert.equal(body.choices[0].message.content, "hello");
  const profiles = fs.readdirSync(path.join(dataDir, "agy-acp"));
  assert.equal(profiles.length, 1);
  assert.equal(fs.statSync(path.join(dataDir, "agy-acp", profiles[0])).mode & 0o777, 0o700);
});

test("an unconfigured server answers agy-acp requests with a local 424, never the direct path", async () => {
  delete process.env.OMNIROUTE_AGY_ACP_BINARY;
  const executor = new AntigravityExecutor();
  const result = await executor.execute({
    model: "gemini-4-neon-high",
    stream: false,
    body: { messages: [{ role: "user", content: "hi" }] },
    credentials: { connectionId: "conn-agy-2", providerSpecificData: { transport: "agy-acp" } },
  } as never);
  assert.equal(result.url, "agy-acp://stdio");
  assert.equal(result.response.status, 424);
  const body = (await result.response.json()) as { error: { code: string } };
  assert.equal(body.error.code, "agy_acp_binary_not_configured");
});
