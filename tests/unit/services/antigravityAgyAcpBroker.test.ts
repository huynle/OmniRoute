import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const { AgyAcpToolBroker } = await import("../../../open-sse/services/antigravityAgyAcpBroker.ts");

type JsonRecord = Record<string, unknown>;

const brokers: Array<{ close(): Promise<void> }> = [];
test.after(async () => {
  await Promise.all(brokers.map((broker) => broker.close()));
});

async function startBroker() {
  const broker = new AgyAcpToolBroker();
  brokers.push(broker);
  await broker.start();
  return broker;
}

function envOf(server: JsonRecord): Record<string, string> {
  return Object.fromEntries(
    (server.env as Array<{ name: string; value: string }>).map(({ name, value }) => [name, value])
  );
}

/** Minimal MCP stdio client driving the generated shim exactly as agy would. */
function launchShim(server: JsonRecord) {
  const child = spawn(String(server.command), server.args as string[], {
    env: { PATH: process.env.PATH, ...envOf(server) },
    stdio: ["pipe", "pipe", "pipe"],
  });
  let buffer = "";
  let nextId = 1;
  const waiting = new Map<number, (message: JsonRecord) => void>();
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk: string) => {
    buffer += chunk;
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      const message = JSON.parse(buffer.slice(0, newline)) as JsonRecord;
      buffer = buffer.slice(newline + 1);
      waiting.get(message.id as number)?.(message);
      newline = buffer.indexOf("\n");
    }
  });
  return {
    request(method: string, params: JsonRecord = {}): Promise<JsonRecord> {
      const id = nextId++;
      return new Promise((resolve) => {
        waiting.set(id, resolve);
        child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id, method, params })}\n`);
      });
    },
    notify(method: string, params: JsonRecord = {}) {
      child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method, params })}\n`);
    },
    close() {
      child.kill("SIGTERM");
    },
  };
}

test("registers the MCP server under a neutral name (agy shows it to Google as mcp_<name>_<tool>)", async () => {
  const broker = await startBroker();
  assert.equal(broker.bind().mcpServer.name, "tools");
});

test("creates an owner-only socket in a private directory", async () => {
  const broker = await startBroker();
  const socketPath = broker.socketPath;
  assert.ok(socketPath.length < 100, "socket path must fit the Unix socket limit");
  assert.equal(fs.statSync(path.dirname(socketPath)).mode & 0o777, 0o700);
  assert.ok(fs.statSync(socketPath).isSocket());
});

test("serves the current turn tool catalog and forwards calls through the MCP shim", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  const calls: unknown[] = [];
  binding.setCatalog([
    { name: "submit_tool_batch", description: "batch", inputSchema: { type: "object" } },
  ]);
  binding.setTurn({
    onCall: async (name, args) => {
      calls.push({ name, args });
      return { text: "batch-result", isError: false };
    },
  });

  const shim = launchShim(binding.mcpServer);
  try {
    const init = await shim.request("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "agy", version: "test" },
    });
    assert.equal((init.result as JsonRecord).protocolVersion, "2025-06-18");

    const listed = await shim.request("tools/list");
    assert.deepEqual((listed.result as JsonRecord).tools, [
      { name: "submit_tool_batch", description: "batch", inputSchema: { type: "object" } },
    ]);

    const called = await shim.request("tools/call", {
      name: "submit_tool_batch",
      arguments: { calls: [] },
    });
    assert.deepEqual(called.result, {
      content: [{ type: "text", text: "batch-result" }],
      isError: false,
    });
    assert.deepEqual(calls, [{ name: "submit_tool_batch", args: { calls: [] } }]);
  } finally {
    shim.close();
  }
});

test("a call from a server with an earlier catalog never reaches the current turn", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  const catalog = (description: string) => [
    { name: "submit_tool_batch", description, inputSchema: { type: "object" } },
  ];
  const calls: unknown[] = [];
  binding.setCatalog(catalog("first"));
  const earlier = launchShim(binding.mcpServer);
  binding.setCatalog(catalog("second"));
  const current = launchShim(binding.mcpServer);
  binding.setTurn({
    onCall: async (name) => {
      calls.push(name);
      return { text: "ok", isError: false };
    },
  });
  const call = { name: "submit_tool_batch", arguments: { calls: [] } };
  try {
    const refused = await earlier.request("tools/call", call);
    assert.equal((refused.result as JsonRecord).isError, true);
    assert.deepEqual(calls, []);
    const served = await current.request("tools/call", call);
    assert.equal((served.result as JsonRecord).isError, false);
    assert.equal(calls.length, 1);
  } finally {
    earlier.close();
    current.close();
  }
});

test("serves the session catalog even before a turn starts, as agy lists tools at session creation", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog([{ name: "submit_tool_batch", inputSchema: { type: "object" } }]);
  const shim = launchShim(binding.mcpServer);
  try {
    const listed = await shim.request("tools/list");
    assert.deepEqual(
      ((listed.result as JsonRecord).tools as JsonRecord[]).map((tool) => tool.name),
      ["submit_tool_batch"]
    );
    const called = await shim.request("tools/call", { name: "submit_tool_batch", arguments: {} });
    assert.equal((called.result as JsonRecord).isError, true, "no live turn: refuse the call");
  } finally {
    shim.close();
  }
});

test("returns an empty catalog and refuses calls without an active turn", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  const shim = launchShim(binding.mcpServer);
  try {
    const listed = await shim.request("tools/list");
    assert.deepEqual((listed.result as JsonRecord).tools, []);
    const called = await shim.request("tools/call", { name: "submit_tool_batch", arguments: {} });
    assert.equal((called.result as JsonRecord).isError, true);
  } finally {
    shim.close();
  }
});

test("rejects unknown capability tokens and revoked bindings", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog([{ name: "submit_tool_batch", inputSchema: { type: "object" } }]);
  binding.setTurn({
    onCall: async () => ({ text: "must-not-run", isError: false }),
  });

  const forged = await rawBrokerRequest(broker.socketPath, { token: "forged", op: "list" });
  assert.equal(forged.error, "unauthorized");

  binding.revoke();
  const revoked = await rawBrokerRequest(broker.socketPath, {
    token: envOf(binding.mcpServer).OMNIROUTE_AGY_BROKER_TOKEN,
    op: "list",
  });
  assert.equal(revoked.error, "unauthorized");
});

test("reports call handler failures as MCP tool errors without leaking details", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog([{ name: "submit_tool_batch", inputSchema: { type: "object" } }]);
  binding.setTurn({
    onCall: async () => {
      throw new Error("secret /Users/alice/private detail");
    },
  });
  const shim = launchShim(binding.mcpServer);
  try {
    const called = await shim.request("tools/call", { name: "submit_tool_batch", arguments: {} });
    const result = called.result as JsonRecord;
    assert.equal(result.isError, true);
    assert.doesNotMatch(JSON.stringify(result), /alice|secret/);
  } finally {
    shim.close();
  }
});

test("removes its private socket directory on close", async () => {
  const broker = new AgyAcpToolBroker();
  await broker.start();
  const dir = path.dirname(broker.socketPath);
  await broker.close();
  assert.equal(fs.existsSync(dir), false);
  assert.ok(dir.startsWith(os.tmpdir()) || dir.startsWith("/tmp"));
});

function rawBrokerRequest(socketPath: string, payload: JsonRecord): Promise<JsonRecord> {
  return new Promise((resolve, reject) => {
    const socket = net.createConnection(socketPath);
    let buffer = "";
    socket.setEncoding("utf8");
    socket.on("connect", () => socket.write(`${JSON.stringify(payload)}\n`));
    socket.on("data", (chunk: string) => {
      buffer += chunk;
      const newline = buffer.indexOf("\n");
      if (newline >= 0) {
        socket.end();
        resolve(JSON.parse(buffer.slice(0, newline)) as JsonRecord);
      }
    });
    socket.on("error", reject);
  });
}

async function waitFor<T>(read: () => T | null, timeoutMs = 2_000): Promise<T | null> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const value = read();
    if (value !== null) return value;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  return read();
}

const catalogA = [{ name: "submit_tool_batch", inputSchema: { type: "object" } }];
const catalogB = [
  { name: "submit_tool_batch", description: "changed", inputSchema: { type: "object" } },
];

test("records when agy listed the session catalog, reset by a new catalog", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog(catalogA);
  assert.equal(binding.catalogListedAt(), null);
  const shim = launchShim(binding.mcpServer);
  try {
    const before = Date.now();
    await shim.request("tools/list");
    const listedAt = await waitFor(() => binding.catalogListedAt());
    assert.ok(listedAt !== null && listedAt >= before && listedAt <= Date.now());
    binding.setCatalog(catalogA);
    assert.equal(binding.catalogListedAt(), null, "a new session catalog has not been listed yet");
  } finally {
    shim.close();
  }
});

// Prod 2026-12-15: OmniRoute's event loop stalled past agy's ~5 s MCP preload deadline while the
// shim waited on the broker for tools/list. The listing must not depend on OmniRoute at all.
test("answers tools/list from the session catalog without a broker round trip", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog(catalogA);
  const server = binding.mcpServer;
  const unreachable = {
    ...server,
    env: (server.env as Array<{ name: string; value: string }>).map((entry) =>
      entry.name === "OMNIROUTE_AGY_BROKER_SOCKET"
        ? { ...entry, value: "/nonexistent/b.sock" }
        : entry
    ),
  };
  const shim = launchShim(unreachable);
  try {
    const listed = await shim.request("tools/list");
    assert.deepEqual((listed.result as JsonRecord).tools, catalogA);
  } finally {
    shim.close();
  }
});

test("an unchanged catalog keeps the server descriptor; a changed one gets a new one", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog(catalogA);
  const first = JSON.stringify(binding.mcpServer);
  binding.setCatalog(catalogA.map((tool) => ({ ...tool })));
  assert.equal(JSON.stringify(binding.mcpServer), first, "agy reuses an identical descriptor");
  binding.setCatalog(catalogB);
  assert.notEqual(JSON.stringify(binding.mcpServer), first);
  const shim = launchShim(binding.mcpServer);
  try {
    const listed = await shim.request("tools/list");
    assert.deepEqual((listed.result as JsonRecord).tools, catalogB);
  } finally {
    shim.close();
  }
});

test("a listing agy cancelled does not count as loaded", async () => {
  const broker = await startBroker();
  const binding = broker.bind();
  binding.setCatalog(catalogA);
  const shim = launchShim(binding.mcpServer);
  try {
    await shim.request("tools/list");
    assert.ok(await waitFor(() => binding.catalogListedAt()));
    // agy gives up at its preload deadline and cancels the request it was waiting on (id 1).
    shim.notify("notifications/cancelled", { requestId: 1, reason: "context deadline exceeded" });
    const voided = await waitFor(() => (binding.catalogListedAt() === null ? true : null));
    assert.equal(voided, true);
  } finally {
    shim.close();
  }
});
