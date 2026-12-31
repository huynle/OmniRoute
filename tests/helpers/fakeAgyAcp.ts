import fs from "node:fs";
import path from "node:path";

const FAKE_AGY = String.raw`#!/usr/bin/env node
const fs = require("node:fs");
const path = require("node:path");

const args = process.argv.slice(2);
const appDataIndex = args.indexOf("--app-data-dir");
if (appDataIndex >= 0 && path.isAbsolute(args[appDataIndex + 1] || "")) {
  // Mirror official agy 1.5.18: an absolute app data dir fails session startup.
  process.stderr.write("must not be absolute\n");
  process.exit(2);
}
const appDataDir = process.env.HOME || process.cwd();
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
let authenticated = false;
const sessionMcp = new Map();

// Official agy connects session MCP servers and lists their tools once, when the
// session is created or loaded, then reuses that listing for every prompt. Like agy 1.5.x
// (verified 2026-12-12), a server it already loaded in this process is reused by later
// sessions with the same descriptor without listing again; a failed one is retried.
const loadedMcp = new Map();
let preloadMisses = 0;
async function connectSessionMcp(sessionId, servers) {
  // Like official agy when the MCP server misses its ~5 s preload deadline (2026-12-11): the
  // session is created anyway, without the server's tools.
  if (
    servers[0] &&
    (scenario === "mcp-preload-timeout" ||
      (scenario === "mcp-preload-timeout-once" && preloadMisses === 0) ||
      (scenario === "mcp-preload-timeout-twice" && preloadMisses < 2))
  ) {
    preloadMisses += 1;
    log("mcp-tools.jsonl", { sessionId, preloadFailed: true });
    sessionMcp.set(sessionId, { client: null, tools: [] });
    return;
  }
  const server = servers[0];
  if (!server) {
    sessionMcp.set(sessionId, { client: null, tools: [] });
    return;
  }
  const descriptor = JSON.stringify(server);
  const cached = loadedMcp.get(descriptor);
  if (cached) {
    log("mcp-tools.jsonl", { sessionId, reused: true });
    sessionMcp.set(sessionId, cached);
    return;
  }
  const client = startMcp(server);
  // A listing that is slow but inside agy's deadline still loads the server (agy 1.5.x accepted
  // one at 4.8 s, 2026-12-15).
  if (scenario === "mcp-slow-list") await new Promise((resolve) => setTimeout(resolve, 300));
  await client.request("initialize", { protocolVersion: "2025-06-18", capabilities: {} });
  const listed = await client.request("tools/list");
  if (scenario === "mcp-list-cancelled") {
    // agy hit its deadline first: it cancels the request and runs the session without the tools.
    client.notify("notifications/cancelled", { requestId: 2, reason: "context deadline exceeded" });
    log("mcp-tools.jsonl", { sessionId, preloadFailed: true });
    await new Promise((resolve) => setTimeout(resolve, 50));
    client.close();
    sessionMcp.set(sessionId, { client: null, tools: [] });
    return;
  }
  const tools = (listed.result && listed.result.tools) || [];
  log("mcp-tools.jsonl", { sessionId, tools });
  const loaded = { client, tools };
  loadedMcp.set(descriptor, loaded);
  sessionMcp.set(sessionId, loaded);
}
const permissionWaiters = new Map();
let permissionSequence = 0;

function promptText(prompt) {
  return (prompt || [])
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n");
}

function startMcp(server) {
  const { spawn } = require("node:child_process");
  const env = { PATH: process.env.PATH };
  for (const entry of server.env || []) env[entry.name] = entry.value;
  const child = spawn(server.command, server.args || [], { env, stdio: ["pipe", "pipe", "ignore"] });
  let buf = "";
  let nextId = 1;
  const waiting = new Map();
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk) => {
    buf += chunk;
    let nl = buf.indexOf("\n");
    while (nl >= 0) {
      const msg = JSON.parse(buf.slice(0, nl));
      buf = buf.slice(nl + 1);
      const resolve = waiting.get(msg.id);
      if (resolve) resolve(msg);
      nl = buf.indexOf("\n");
    }
  });
  return {
    request(method, params) {
      const id = nextId++;
      return new Promise((resolve) => {
        waiting.set(id, resolve);
        child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params: params || {} }) + "\n");
      });
    },
    notify(method, params) {
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method, params: params || {} }) + "\n");
    },
    close() {
      child.kill("SIGTERM");
    },
  };
}

function askPermission(sessionId, rawInput) {
  permissionSequence += 1;
  const id = "tool-perm-" + permissionSequence;
  return new Promise((resolve) => {
    permissionWaiters.set(id, resolve);
    send({
      id,
      method: "session/request_permission",
      params: {
        sessionId,
        toolCall: { toolCallId: "tc-" + permissionSequence, title: "submit_tool_batch", kind: "other", rawInput },
        options: [
          { optionId: "allow", name: "Allow", kind: "allow_once" },
          { optionId: "reject", name: "Reject", kind: "reject_once" },
        ],
      },
    });
  });
}

const textUpdate = (sessionId, text) =>
  send({
    method: "session/update",
    params: {
      sessionId,
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } },
    },
  });

async function runToolPrompt(message, params) {
  const sessionId = params.sessionId;
  const session = sessionMcp.get(sessionId) || { client: null, tools: [] };
  // The plan file decides which tools the "model" calls; without it, the prompt names the tool.
  const planFile = path.join(appDataDir, "tool-plan.json");
  const named = /call the tool (\w+)/.exec(promptText(params.prompt));
  const plan = fs.existsSync(planFile)
    ? JSON.parse(fs.readFileSync(planFile, "utf8"))
    : { calls: [{ name: named && named[1], arguments: { q: "x" } }] };
  const mcp = session.client;
  if (!mcp || !session.tools.some((tool) => tool.name === "submit_tool_batch")) {
    textUpdate(sessionId, "no client tools were listed for this session");
    return send({ id: message.id, result: { stopReason: "end_turn" } });
  }
  {
    textUpdate(sessionId, "Let me check. ");
    const outcome = await askPermission(sessionId, plan);
    if (outcome.outcome !== "selected" || outcome.optionId !== "allow") {
      textUpdate(sessionId, "permission denied");
      return send({ id: message.id, result: { stopReason: "end_turn" } });
    }
    if (scenario === "tool-crash-while-awaiting") {
      void mcp.request("tools/call", { name: "submit_tool_batch", arguments: plan }).catch(() => {});
      setTimeout(() => process.exit(17), 120);
      return;
    }
    const called = await mcp.request("tools/call", { name: "submit_tool_batch", arguments: plan });
    if (scenario === "tool-continuation-denied-once") {
      const marker = path.join(appDataDir, "tool-denied-once");
      if (!fs.existsSync(marker)) {
        fs.writeFileSync(marker, "1");
        await askPermission(sessionId, { CommandLine: "python3 -c 'print(1)'" });
        return send({ id: message.id, result: { stopReason: "end_turn" } });
      }
    }
    if (scenario === "tool-continuation-rpc-error-once") {
      const marker = path.join(appDataDir, "tool-rpc-error-once");
      if (!fs.existsSync(marker)) {
        fs.writeFileSync(marker, "1");
        return send({ id: message.id, error: { code: -32000, message: "continuation stream failed" } });
      }
    }
    const text = called.result.content[0].text;
    textUpdate(sessionId, called.result.isError ? "tool error: " + text : "tool results: " + text);
    send({
      id: message.id,
      result: { stopReason: "end_turn", usage: { inputTokens: 9, outputTokens: 4, totalTokens: 13 } },
    });
  }
}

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
  if (!message.method && permissionWaiters.has(message.id)) {
    const resolve = permissionWaiters.get(message.id);
    permissionWaiters.delete(message.id);
    return resolve((message.result || {}).outcome || {});
  }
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
        authMethods: [
          { id: "oauth-personal", name: "Log in with Google" },
          { id: "gemini-api-key", name: "Gemini API key" },
        ],
      },
    });
  }
  if (message.method === "authenticate") {
    if (scenario === "login-required") {
      return send({ id: message.id, error: { code: -32000, message: "Authentication required" } });
    }
    authenticated = params.methodId === "oauth-personal";
    return send({ id: message.id, result: {} });
  }
  if ((message.method === "session/new" || message.method === "session/load") && !authenticated) {
    return send({ id: message.id, error: { code: -32000, message: "Authentication required" } });
  }
  if (message.method === "session/new") {
    const failNextNew = path.join(appDataDir, "fail-next-session-new");
    if (fs.existsSync(failNextNew)) {
      fs.unlinkSync(failNextNew);
      return send({
        id: message.id,
        error: { code: -32000, message: "transient session/new failure" },
      });
    }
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
    // Fixed now: other sessions may open while this one connects its MCP servers.
    const sessionId = "session-" + ++sessionSequence;
    return void connectSessionMcp(sessionId, params.mcpServers || []).then(() =>
      send({
      id: message.id,
      result: {
        sessionId,
        models: {
          currentModelId: "gemini-4-neon-high",
          availableModels: [
            { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon High" },
            { modelId: "gemini-4-neon-low", name: "Gemini 4 Neon Low" },
            { modelId: "gemini-4-argon-medium", name: "Gemini 4 Argon Medium" },
            { modelId: "gemini-4-argon-high", name: "Gemini 4 Argon High" },
            { modelId: "claude-sonnet-4-6", name: "Claude Sonnet 4.6" },
          ],
        },
      },
    }));
  }
  if (message.method === "session/load") {
    return void connectSessionMcp(params.sessionId, params.mcpServers || []).then(() => send({
      id: message.id,
      result: {
        sessionId: params.sessionId,
        models: {
          currentModelId: "gemini-4-neon-high",
          availableModels: [
            { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon High" },
            { modelId: "gemini-4-neon-low", name: "Gemini 4 Neon Low" },
            { modelId: "gemini-4-argon-medium", name: "Gemini 4 Argon Medium" },
            { modelId: "gemini-4-argon-high", name: "Gemini 4 Argon High" },
            { modelId: "claude-sonnet-4-6", name: "Claude Sonnet 4.6" },
          ],
        },
      },
    }));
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
    const recoveredContinuation =
      (scenario === "tool-continuation-denied-once" &&
        fs.existsSync(path.join(appDataDir, "tool-denied-once"))) ||
      (scenario === "tool-continuation-rpc-error-once" &&
        fs.existsSync(path.join(appDataDir, "tool-rpc-error-once")));
    if (promptText(params.prompt).includes("use tools") && !recoveredContinuation) {
      return void runToolPrompt(message, params);
    }
    if (scenario === "slow") {
      pendingPrompts.set(params.sessionId, message.id);
      return;
    }
    if (scenario === "image" || scenario === "image-none") {
      // Like official agy 1.5.19: uploaded images land in brain/<sessionId>/.user_uploaded, generated
      // ones in brain/<sessionId>/<name>_<ms>.jpg; ACP only carries a text reply.
      const dir = path.join(appDataDir, ".gemini", "antigravity-cli", "brain", params.sessionId);
      fs.mkdirSync(path.join(dir, ".user_uploaded"), { recursive: true });
      const blocks = params.prompt || [];
      blocks.filter((b) => b.type === "image").forEach((b, i) => {
        fs.writeFileSync(path.join(dir, ".user_uploaded", "uploaded_media_" + i + ".jpg"), Buffer.from(b.data, "base64"));
      });
      const text = blocks.filter((b) => b.type === "text").map((b) => b.text).join("\n");
      const count = Number((/exactly (\d+) image/.exec(text) || [])[1] || 1);
      if (scenario === "image") {
        for (let i = 0; i < count; i++) {
          fs.writeFileSync(path.join(dir, "picture_" + (1000 + i) + ".jpg"), Buffer.from("JPEG-" + i));
        }
      }
      textUpdate(params.sessionId, "Saved.");
      return send({ id: message.id, result: { stopReason: "end_turn", usage: { inputTokens: 5, outputTokens: 2, totalTokens: 7 } } });
    }
    if (scenario === "reasoning-text") {
      send({
        method: "session/update",
        params: {
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Let me look." } },
        },
      });
      return void setTimeout(() => {
        textUpdate(params.sessionId, "Found it.");
        send({ id: message.id, result: { stopReason: "end_turn", usage: null } });
      }, 100);
    }
    if (scenario === "reasoning-only") {
      // Like official agy on 2026-12-11 after a denied tool attempt: a thought, then a normal
      // end_turn with no message text.
      send({
        method: "session/update",
        params: {
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "Let me look." } },
        },
      });
      // The end comes a moment later, so the client has already seen the thought.
      return void setTimeout(() => send({ id: message.id, result: { stopReason: "end_turn", usage: { inputTokens: 5, outputTokens: 4, thoughtTokens: 4, totalTokens: 9 } } }), 300);
    }
    if (scenario === "quota-notice") {
      // Like official agy on 2026-12-19 once the account's daily quota is gone: no retries, the
      // notice arrives as the turn's message text, then a normal end_turn.
      textUpdate(
        params.sessionId,
        "\n\u26a0 Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 23h26m45s.\n"
      );
      return void setTimeout(() => send({ id: message.id, result: { stopReason: "end_turn", usage: null } }), 50);
    }
    if (scenario === "quota-lead-whitespace") {
      // The same notice with its leading newline in a chunk of its own.
      textUpdate(params.sessionId, "\n");
      textUpdate(params.sessionId, "\u26a0 Individual quota reached. Resets in 23h26m45s.\n");
      return void setTimeout(() => send({ id: message.id, result: { stopReason: "end_turn", usage: null } }), 50);
    }
    if (scenario === "warning-answer" || scenario === "quota-mention") {
      // Real answers that only look like the notice: a warning sign, or the words mid-reply.
      if (scenario === "warning-answer") textUpdate(params.sessionId, "\u26a0 Careful: this deletes files.");
      else {
        textUpdate(params.sessionId, "Sure. ");
        textUpdate(params.sessionId, "\u26a0 Individual quota reached is what Antigravity prints.");
      }
      return void setTimeout(() => send({ id: message.id, result: { stopReason: "end_turn", usage: null } }), 50);
    }
    if (scenario === "quota-429") {
      // Like official agy 1.5.19 on an exhausted quota: nothing over ACP, retry lines in its
      // own log file (named by pid under $HOME/.gemini/antigravity-cli/log), until cancelled.
      pendingPrompts.set(params.sessionId, message.id);
      const dir = path.join(appDataDir, ".gemini", "antigravity-cli", "log");
      fs.mkdirSync(dir, { recursive: true });
      const file = path.join(dir, "acp-server-20261128_194315-" + process.pid + ".log");
      let attempt = 0;
      const timer = setInterval(() => {
        if (!pendingPrompts.has(params.sessionId) || attempt >= 7) return clearInterval(timer);
        attempt += 1;
        fs.appendFileSync(
          file,
          "I1128 22:49:38.050441   17366 run.go:308] Run: attempt " + attempt +
            " failed (transport error (ResourceExhausted, HTTP 429): Resource has been exhausted" +
            " (e.g. check quota).), retrying in 4s\n"
        );
      }, 40);
      return;
    }
    if (scenario === "context-usage") {
      // Like official agy 1.5.x (verified 2026-12-16): usage_update carries the context the next
      // model call sends (used of size), while the final usage sums every internal model call
      // of the prompt (here three calls of 30K, 40K and 50K tokens).
      for (const used of [30000, 50000, 40000]) {
        send({
          method: "session/update",
          params: { sessionId: params.sessionId, update: { sessionUpdate: "usage_update", used, size: 1048576 } },
        });
      }
      textUpdate(params.sessionId, "hello");
      return send({
        id: message.id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 30000, cachedReadTokens: 90000, outputTokens: 7, thoughtTokens: 3, totalTokens: 120007 },
        },
      });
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
    // Live agy 1.5.x often finishes a prompt without any usage block.
    if (scenario === "no-usage") {
      return send({ id: message.id, result: { stopReason: "end_turn" } });
    }
    if (scenario === "large-usage") {
      return send({
        id: message.id,
        result: {
          stopReason: "end_turn",
          usage: { inputTokens: 100000, cachedReadTokens: 20000, outputTokens: 7, totalTokens: 120007 },
        },
      });
    }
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
