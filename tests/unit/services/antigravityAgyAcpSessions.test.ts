import assert from "node:assert/strict";
import test from "node:test";

import type { AgyAcpSession } from "../../../open-sse/services/antigravityAgyAcpSupervisor.ts";

const { AgyAcpBridgeError } =
  await import("../../../open-sse/services/antigravityAgyAcpSupervisor.ts");
const { AgyAcpConversationRegistry } =
  await import("../../../open-sse/services/antigravityAgyAcpSessions.ts");

type SessionOptions = {
  cwd?: string;
  mcpServers?: Array<Record<string, unknown>>;
};

class FakeSessionDriver {
  generation = 1;
  running = true;
  creates = 0;
  loads = 0;
  private sequence = 0;
  createGate: Promise<void> | null = null;

  async start(): Promise<void> {
    if (!this.running) {
      this.running = true;
      this.generation += 1;
    }
  }

  async createSession(_options: SessionOptions = {}): Promise<AgyAcpSession> {
    this.creates += 1;
    await this.createGate;
    this.sequence += 1;
    return {
      sessionId: `session-${this.sequence}`,
      currentModelId: "model",
      availableModels: [{ modelId: "model" }],
    };
  }

  async loadSession(sessionId: string, _options: SessionOptions = {}): Promise<AgyAcpSession> {
    this.loads += 1;
    return {
      sessionId,
      currentModelId: "model",
      availableModels: [{ modelId: "model" }],
    };
  }
}

const scope = {
  ownerId: "owner-1",
  connectionId: "connection-1",
  conversationId: "conversation-1",
};

async function expectCode(promise: Promise<unknown>, code: string): Promise<void> {
  await assert.rejects(promise, (error: unknown) => {
    assert.ok(error instanceof AgyAcpBridgeError);
    assert.equal(error.code, code);
    return true;
  });
}

test("maps one owner, connection, and conversation scope to one ACP session", async () => {
  const driver = new FakeSessionDriver();
  const registry = new AgyAcpConversationRegistry(driver);

  const first = await registry.resolve(scope);
  const same = await registry.resolve(scope);
  const otherOwner = await registry.resolve({ ...scope, ownerId: "owner-2" });
  const otherConnection = await registry.resolve({
    ...scope,
    connectionId: "connection-2",
  });

  assert.equal(first.sessionId, same.sessionId);
  assert.notEqual(otherOwner.sessionId, first.sessionId);
  assert.notEqual(otherConnection.sessionId, first.sessionId);
  assert.equal(driver.creates, 3);
});

test("coalesces concurrent session creation for the same conversation scope", async () => {
  const driver = new FakeSessionDriver();
  let releaseCreate: () => void = () => {};
  driver.createGate = new Promise<void>((resolve) => {
    releaseCreate = resolve;
  });
  const registry = new AgyAcpConversationRegistry(driver);

  const first = registry.resolve(scope);
  const second = registry.resolve(scope);
  releaseCreate();

  const [firstResult, secondResult] = await Promise.all([first, second]);
  assert.equal(firstResult.sessionId, secondResult.sessionId);
  assert.equal(driver.creates, 1);
});

test("loads an idle persisted ACP session after the process generation changes", async () => {
  const driver = new FakeSessionDriver();
  const registry = new AgyAcpConversationRegistry(driver);
  const created = await registry.resolve(scope);

  driver.generation = 2;
  const loaded = await registry.resolve(scope);

  assert.equal(loaded.sessionId, created.sessionId);
  assert.equal(loaded.generation, 2);
  assert.equal(driver.creates, 1);
  assert.equal(driver.loads, 1);
});

test("starts a stopped process before deciding whether an idle session is current", async () => {
  const driver = new FakeSessionDriver();
  const registry = new AgyAcpConversationRegistry(driver);
  const created = await registry.resolve(scope);

  driver.running = false;
  const loaded = await registry.resolve(scope);

  assert.equal(loaded.sessionId, created.sessionId);
  assert.equal(loaded.generation, 2);
  assert.equal(driver.loads, 1);
});

test("reports continuation loss instead of loading a pending tool turn after restart", async () => {
  const driver = new FakeSessionDriver();
  const registry = new AgyAcpConversationRegistry(driver);
  await registry.resolve(scope);
  registry.transition(scope, "idle", "model-running");
  registry.transition(scope, "model-running", "waiting-for-client-tool");

  driver.generation = 2;

  await expectCode(registry.resolve(scope), "agy_acp_continuation_lost");
  assert.equal(driver.loads, 0);
});

test("enforces explicit conversation turn state transitions", async () => {
  const driver = new FakeSessionDriver();
  const registry = new AgyAcpConversationRegistry(driver);
  await registry.resolve(scope);

  registry.transition(scope, "idle", "model-running");
  registry.transition(scope, "model-running", "waiting-for-client-tool");
  registry.transition(scope, "waiting-for-client-tool", "model-running");
  registry.transition(scope, "model-running", "idle");

  assert.equal(registry.get(scope)?.phase, "idle");
  assert.throws(
    () => registry.transition(scope, "waiting-for-client-tool", "model-running"),
    (error: unknown) => {
      assert.ok(error instanceof AgyAcpBridgeError);
      assert.equal(error.code, "agy_acp_invalid_turn_state");
      return true;
    }
  );
});
