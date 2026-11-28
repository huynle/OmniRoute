import fs from "node:fs";
import path from "node:path";

const FAKE_AGY = String.raw`#!/usr/bin/env node
const fs = require("node:fs");
const path = require("node:path");

const args = process.argv.slice(2);
const appDataIndex = args.indexOf("--app-data-dir");
const appDataDir = appDataIndex >= 0 ? args[appDataIndex + 1] : process.cwd();
fs.mkdirSync(appDataDir, { recursive: true });
const scenarioFile = path.join(appDataDir, "scenario");
const scenario = fs.existsSync(scenarioFile)
  ? fs.readFileSync(scenarioFile, "utf8").trim()
  : "normal";
const log = (name, value) =>
  fs.appendFileSync(path.join(appDataDir, name), JSON.stringify(value) + "\n");
const send = (message) =>
  process.stdout.write(JSON.stringify({ jsonrpc: "2.0", ...message }) + "\n");

if (args.includes("--version")) {
  process.stdout.write("1.5.18\n");
  process.exit(0);
}

log("spawns.jsonl", { args });
let buffer = "";
let sessionSequence = 0;
const pendingPrompts = new Map();
let pendingPermission = null;

process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  buffer += chunk;
  let newline = buffer.indexOf("\n");
  while (newline >= 0) {
    const line = buffer.slice(0, newline).trim();
    buffer = buffer.slice(newline + 1);
    if (line) handle(JSON.parse(line));
    newline = buffer.indexOf("\n");
  }
});
process.stdin.on("end", () => process.exit(0));

function handle(message) {
  log("frames.jsonl", message);
  const params = message.params || {};
  if (!message.method && message.id === "perm-1") {
    log("permissions.jsonl", message);
    const pending = pendingPermission;
    pendingPermission = null;
    if (!pending) return;
    const outcome = (message.result || {}).outcome || {};
    const allowed = outcome.outcome === "selected" && outcome.optionId === "allow-once-id";
    send({
      method: "session/update",
      params: {
        sessionId: pending.sessionId,
        update: {
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: allowed ? "allowed" : "denied" },
        },
      },
    });
    return send({ id: pending.promptId, result: { stopReason: "end_turn" } });
  }
  if (message.method === "initialize") {
    if (scenario === "startup-timeout") return;
    return send({
      id: message.id,
      result: {
        protocolVersion: scenario === "bad-protocol" ? 99 : 1,
        agentCapabilities: {
          promptCapabilities: { image: true, audio: false, embeddedContext: true },
          sessionCapabilities: { resume: {}, close: {}, load: {}, list: {} },
        },
        agentInfo: { name: "Fake Antigravity ACP", version: "1.5.18-test" },
      },
    });
  }
  if (message.method === "session/new") {
    if (scenario === "rpc-error") {
      return send({
        id: message.id,
        error: {
          code: -32000,
          message:
            "private-token-123 at /Users/alice/private/profile.json\n    at secret stack",
        },
      });
    }
    sessionSequence += 1;
    return send({
      id: message.id,
      result: {
        sessionId: "session-" + sessionSequence,
        models: {
          currentModelId: "gemini-4-neon-high",
          availableModels: [
            { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon High" },
            { modelId: "claude-sonnet-4-6", name: "Claude Sonnet 4.6" },
          ],
        },
      },
    });
  }
  if (message.method === "session/load") {
    return send({
      id: message.id,
      result: {
        sessionId: params.sessionId,
        models: {
          currentModelId: "gemini-4-neon-high",
          availableModels: [
            { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon High" },
            { modelId: "claude-sonnet-4-6", name: "Claude Sonnet 4.6" },
          ],
        },
      },
    });
  }
  if (message.method === "session/set_model") {
    return send({ id: message.id, result: {} });
  }
  if (message.method === "session/prompt") {
    const crashMarker = path.join(appDataDir, "crashed-once");
    if (scenario === "crash-once" && !fs.existsSync(crashMarker)) {
      fs.writeFileSync(crashMarker, "1");
      process.exit(17);
    }
    if (scenario === "permission") {
      pendingPermission = { sessionId: params.sessionId, promptId: message.id };
      return send({
        id: "perm-1",
        method: "session/request_permission",
        params: {
          sessionId: params.sessionId,
          toolCall: {
            toolCallId: "tc-1",
            title: "omniroute/submit_tool_batch",
            kind: "other",
            rawInput: { calls: [{ name: "get_weather", arguments: { city: "Austin" } }] },
          },
          options: [
            { optionId: "allow-once-id", name: "Allow", kind: "allow_once" },
            { optionId: "allow-always-id", name: "Always", kind: "allow_always" },
            { optionId: "reject-once-id", name: "Reject", kind: "reject_once" },
          ],
        },
      });
    }
    if (scenario === "slow") {
      pendingPrompts.set(params.sessionId, message.id);
      return;
    }
    send({
      method: "session/update",
      params: {
        sessionId: params.sessionId,
        update: {
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "hello" },
        },
      },
    });
    return send({
      id: message.id,
      result: {
        stopReason: "end_turn",
        usage: { inputTokens: 5, outputTokens: 1, totalTokens: 6 },
      },
    });
  }
  if (message.method === "session/cancel") {
    const promptId = pendingPrompts.get(params.sessionId);
    if (promptId !== undefined) {
      pendingPrompts.delete(params.sessionId);
      send({ id: promptId, result: { stopReason: "cancelled" } });
    }
    return;
  }
  if (message.id !== undefined) {
    return send({
      id: message.id,
      error: { code: -32601, message: "unsupported method" },
    });
  }
}
`;

export function createFakeAgyAcp(
  root: string,
  scenario = "normal"
): {
  binaryPath: string;
  profileDir: string;
} {
  const binaryPath = path.join(root, "agy");
  const profileDir = path.join(root, "profile");
  fs.mkdirSync(profileDir, { recursive: true });
  fs.writeFileSync(binaryPath, FAKE_AGY, { mode: 0o755 });
  fs.writeFileSync(path.join(profileDir, "scenario"), scenario);
  return { binaryPath, profileDir };
}

export function readFakeAgyLog(profileDir: string, name: string): Array<Record<string, unknown>> {
  const file = path.join(profileDir, name);
  if (!fs.existsSync(file)) return [];
  return fs
    .readFileSync(file, "utf8")
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as Record<string, unknown>);
}

export async function waitForFakeAgyLog(
  profileDir: string,
  name: string,
  predicate: (entry: Record<string, unknown>) => boolean,
  timeoutMs = 2_000
): Promise<Record<string, unknown>> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const match = readFakeAgyLog(profileDir, name).find(predicate);
    if (match) return match;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  throw new Error(`Timed out waiting for fake agy log ${name}`);
}
