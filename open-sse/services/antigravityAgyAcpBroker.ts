import { randomBytes, timingSafeEqual } from "node:crypto";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

import { logger } from "../utils/logger.ts";

type JsonRecord = Record<string, unknown>;

export type AgyAcpBrokerTool = {
  name: string;
  description?: string;
  inputSchema: JsonRecord;
};

export type AgyAcpBrokerCallResult = {
  text: string;
  isError: boolean;
};

/** Handles calls while one turn is live. The catalog itself belongs to the session. */
export type AgyAcpBrokerTurn = {
  onCall: (name: string, args: unknown) => Promise<AgyAcpBrokerCallResult>;
};

export type AgyAcpBrokerBinding = {
  /** ACP `McpServerStdio` entry handed to `session/new` / `session/load`. */
  readonly mcpServer: JsonRecord;
  /**
   * The session's tool catalog. agy lists MCP tools once, when the session is
   * created or loaded, and caches the result, so this must be set before
   * `session/new` / `session/load` and stay fixed for the session.
   */
  setCatalog(tools: AgyAcpBrokerTool[]): void;
  /**
   * When agy last listed the current catalog (epoch ms), or null when it has not since
   * `setCatalog`. agy lists during `session/new` / `session/load` and gives up after a short
   * deadline, so a listing that is missing or late means the session runs without client tools.
   */
  catalogListedAt(): number | null;
  setTurn(turn: AgyAcpBrokerTurn): void;
  clearTurn(): void;
  revoke(): void;
};

// agy exposes MCP tools to the model, and therefore to Google, as mcp_<server>_<tool>.
// A neutral name keeps the bridge from announcing itself in every request.
const MCP_SERVER_NAME = "tools";
const log = logger("AGY_ACP");
const MAX_FRAME_CHARS = 4 * 1024 * 1024;
const GENERIC_CALL_ERROR = "OmniRoute could not complete the client tool call.";

/**
 * The stdio MCP server agy launches for each session. It is deliberately
 * dependency-free and holds no credentials: it relays MCP `tools/list` and
 * `tools/call` to the broker socket using a session-scoped capability token.
 * It is written to the broker's private directory at runtime so it does not
 * depend on how the Next.js standalone bundle packages source files.
 */
const SHIM_SOURCE = String.raw`"use strict";
const net = require("node:net");
const socketPath = process.env.OMNIROUTE_AGY_BROKER_SOCKET;
const token = process.env.OMNIROUTE_AGY_BROKER_TOKEN;
const send = (message) =>
  process.stdout.write(JSON.stringify({ jsonrpc: "2.0", ...message }) + "\n");

function broker(payload) {
  return new Promise((resolve) => {
    const socket = net.createConnection(socketPath);
    let buffer = "";
    socket.setEncoding("utf8");
    socket.on("connect", () => socket.write(JSON.stringify({ token, ...payload }) + "\n"));
    socket.on("data", (chunk) => {
      buffer += chunk;
      const newline = buffer.indexOf("\n");
      if (newline < 0) return;
      socket.end();
      try {
        resolve(JSON.parse(buffer.slice(0, newline)));
      } catch {
        resolve({ error: "invalid_broker_reply" });
      }
    });
    socket.on("error", () => resolve({ error: "broker_unavailable" }));
  });
}

async function handle(message) {
  const params = message.params || {};
  const id = message.id;
  if (message.method === "initialize") {
    return send({
      id,
      result: {
        protocolVersion: params.protocolVersion || "2025-06-18",
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: "omniroute-client-tools", version: "1" },
      },
    });
  }
  if (id === undefined || id === null) return;
  if (message.method === "ping") return send({ id, result: {} });
  if (message.method === "tools/list") {
    const reply = await broker({ op: "list" });
    return send({ id, result: { tools: Array.isArray(reply.tools) ? reply.tools : [] } });
  }
  if (message.method === "tools/call") {
    const reply = await broker({ op: "call", name: params.name, arguments: params.arguments });
    const text = typeof reply.text === "string" ? reply.text : "Client tool call failed.";
    return send({
      id,
      result: { content: [{ type: "text", text }], isError: reply.isError !== false },
    });
  }
  send({ id, error: { code: -32601, message: "Method not supported" } });
}

let buffer = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buffer += chunk;
  let newline = buffer.indexOf("\n");
  while (newline >= 0) {
    const line = buffer.slice(0, newline).trim();
    buffer = buffer.slice(newline + 1);
    if (line) {
      let message = null;
      try {
        message = JSON.parse(line);
      } catch {}
      if (message) handle(message);
    }
    newline = buffer.indexOf("\n");
  }
});
process.stdin.on("end", () => process.exit(0));
`;

type BindingState = {
  token: Buffer;
  turn: AgyAcpBrokerTurn | null;
  catalog: AgyAcpBrokerTool[];
  listedAt: number | null;
};

function asRecord(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : {};
}

/**
 * Unix-socket relay between agy's per-session MCP shim and the active
 * OmniRoute turn. One broker serves every session of one supervisor; each
 * session gets its own unguessable capability token, revoked with the session.
 */
export class AgyAcpToolBroker {
  private server: net.Server | null = null;
  private dir: string | null = null;
  private readonly bindings = new Map<string, BindingState>();
  private readonly sockets = new Set<net.Socket>();

  get socketPath(): string {
    if (!this.dir) throw new Error("Antigravity ACP tool broker is not started");
    return path.join(this.dir, "b.sock");
  }

  private get shimPath(): string {
    if (!this.dir) throw new Error("Antigravity ACP tool broker is not started");
    return path.join(this.dir, "mcp-shim.cjs");
  }

  async start(): Promise<void> {
    if (this.server) return;
    // Short base directory: Unix socket paths are limited to ~104 bytes on macOS.
    const base = process.platform === "win32" ? os.tmpdir() : "/tmp";
    const dir = fs.mkdtempSync(path.join(base, "agyb-"));
    fs.chmodSync(dir, 0o700);
    this.dir = dir;
    fs.writeFileSync(this.shimPath, SHIM_SOURCE, { mode: 0o500 });
    const server = net.createServer((socket) => this.onConnection(socket));
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(this.socketPath, () => {
        server.off("error", reject);
        resolve();
      });
    });
    fs.chmodSync(this.socketPath, 0o600);
    this.server = server;
  }

  bind(): AgyAcpBrokerBinding {
    const tokenBytes = randomBytes(32);
    const token = tokenBytes.toString("hex");
    const state: BindingState = { token: tokenBytes, turn: null, catalog: [], listedAt: null };
    this.bindings.set(token, state);
    const mcpServer = {
      name: MCP_SERVER_NAME,
      command: process.execPath,
      args: [this.shimPath],
      env: [
        { name: "OMNIROUTE_AGY_BROKER_SOCKET", value: this.socketPath },
        { name: "OMNIROUTE_AGY_BROKER_TOKEN", value: token },
        ...(process.versions.electron ? [{ name: "ELECTRON_RUN_AS_NODE", value: "1" }] : []),
      ],
    };
    return {
      mcpServer,
      setCatalog: (tools) => {
        state.catalog = tools.map((tool) => ({ ...tool }));
        state.listedAt = null;
      },
      catalogListedAt: () => state.listedAt,
      setTurn: (turn) => {
        state.turn = turn;
      },
      clearTurn: () => {
        state.turn = null;
      },
      revoke: () => {
        state.turn = null;
        this.bindings.delete(token);
      },
    };
  }

  private lookup(token: unknown): BindingState | null {
    if (typeof token !== "string" || token.length !== 64) return null;
    const state = this.bindings.get(token);
    if (!state) return null;
    const presented = Buffer.from(token, "hex");
    return presented.length === state.token.length && timingSafeEqual(presented, state.token)
      ? state
      : null;
  }

  private onConnection(socket: net.Socket): void {
    let buffer = "";
    this.sockets.add(socket);
    socket.on("close", () => this.sockets.delete(socket));
    socket.setEncoding("utf8");
    socket.on("error", () => {});
    socket.on("data", (chunk: string) => {
      buffer += chunk;
      if (buffer.length > MAX_FRAME_CHARS) {
        socket.destroy();
        return;
      }
      const newline = buffer.indexOf("\n");
      if (newline < 0) return;
      const line = buffer.slice(0, newline);
      buffer = "";
      void this.handleFrame(line).then((reply) => {
        if (!socket.destroyed) socket.end(`${JSON.stringify(reply)}\n`);
      });
    });
  }

  private async handleFrame(line: string): Promise<JsonRecord> {
    let frame: JsonRecord;
    try {
      frame = asRecord(JSON.parse(line));
    } catch {
      return { error: "invalid_frame" };
    }
    const state = this.lookup(frame.token);
    if (!state) return { error: "unauthorized" };
    const turn = state.turn;
    log.debug(`broker ${String(frame.op)}`, {
      activeTurn: !!turn,
      tools: state.catalog.length,
    });
    if (frame.op === "list") {
      state.listedAt = Date.now();
      return { tools: state.catalog };
    }
    if (frame.op !== "call") return { error: "unsupported_op" };
    const name = typeof frame.name === "string" ? frame.name : "";
    if (!turn || !state.catalog.some((tool) => tool.name === name)) {
      return { text: "No client tools are available for this step.", isError: true };
    }
    try {
      const result = await turn.onCall(name, frame.arguments);
      return { text: String(result.text), isError: result.isError === true };
    } catch {
      return { text: GENERIC_CALL_ERROR, isError: true };
    }
  }

  async close(): Promise<void> {
    const server = this.server;
    this.server = null;
    this.bindings.clear();
    for (const socket of this.sockets) socket.destroy();
    this.sockets.clear();
    if (server) await new Promise<void>((resolve) => server.close(() => resolve()));
    if (this.dir) fs.rmSync(this.dir, { recursive: true, force: true });
    this.dir = null;
  }
}
