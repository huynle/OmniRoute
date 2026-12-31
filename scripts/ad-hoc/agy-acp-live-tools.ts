/**
 * Live check that agy keeps each request's client tools apart (local testing only, not for a server).
 *
 * Step 1 opens sessions like real requests do, but stops before the prompt: no model request.
 * Step 2 (`--with-prompts`) lets the model call the tools. The whole run sends at most 12 prompts.
 *
 * agy signs in by itself with the login it already has; this script never runs `agy acp --login` and
 * never reads a login. On a Mac that login is in the Keychain, which agy also finds from an empty
 * profile. WITHOUT a valid login agy may open a browser sign-in by itself (not tested): close it, a
 * sign-in would replace the login agy normally uses. The check stops at the first login or start
 * error.
 *
 * It prints only its own results and error codes: no text from agy or the model, no account.
 * It works in a new temporary profile, removed at the end.
 *
 * Usage:
 *   AGY_BIN=/abs/agy node --import tsx/esm --import ./open-sse/utils/setupPolyfill.ts \
 *     scripts/ad-hoc/agy-acp-live-tools.ts [--with-prompts]
 */
import { execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

type JsonRecord = Record<string, unknown>;
type ToolCall = { id: string; function: { name: string } };

export const MAX_PROMPTS = 12;
const PRODUCTION_AGY = "1.5.19";
const MODEL = "gemini-4-neon-low";
const MAX_LEGS = 3;
const STOPPED = "live_check_no_prompt";

const tool = (name: string) => ({
  type: "function",
  function: {
    name,
    description: "Returns a code word.",
    parameters: { type: "object", properties: { q: { type: "string" } }, required: ["q"] },
  },
});
const useTool = (name: string) =>
  `Please use tools: call the tool ${name} once with q set to "x". Then answer with only the code word it returned.`;

/** Keeps OmniRoute's log lines off the console: they can carry agy's own text. */
async function withSilentConsole<T>(run: () => Promise<T>): Promise<T> {
  const names = ["debug", "log", "info", "warn", "error"] as const;
  const original = names.map((name) => console[name]);
  names.forEach((name) => {
    console[name] = () => {};
  });
  try {
    return await run();
  } finally {
    names.forEach((name, index) => {
      console[name] = original[index];
    });
  }
}

type CheckOptions = {
  binaryPath: string;
  profileDir: string;
  withPrompts: boolean;
  /** Can only lower the limit. */
  maxPrompts?: number;
  print?: (line: string) => void;
};

export function runLiveToolsCheck(
  options: CheckOptions
): Promise<{ failures: number; prompts: number }> {
  const print = options.print ?? console.log.bind(console);
  return withSilentConsole(() => check({ ...options, print }));
}

async function check(
  options: CheckOptions & { print: (line: string) => void }
): Promise<{ failures: number; prompts: number }> {
  const { AgyAcpConnectionRuntime } =
    await import("../../open-sse/services/antigravityAgyAcpRuntime.ts");
  const { AgyAcpBridgeError } =
    await import("../../open-sse/services/antigravityAgyAcpSupervisor.ts");
  const { print } = options;
  const cwd = path.join(options.profileDir, "workspace");
  fs.mkdirSync(cwd, { recursive: true, mode: 0o700 });
  const runtime = new AgyAcpConnectionRuntime({
    binaryPath: options.binaryPath,
    profileDir: options.profileDir,
    cwd,
    startupTimeoutMs: 60_000,
    requestTimeoutMs: 60_000,
    toolTimeoutMs: 60_000,
  });

  const limit = Math.min(MAX_PROMPTS, options.maxPrompts ?? MAX_PROMPTS);
  let prompts = 0;
  let failures = 0;
  // Every prompt of the runtime goes through here, so nothing can send more than the limit.
  const { supervisor } = runtime;
  const sendPrompt = supervisor.prompt.bind(supervisor);
  supervisor.prompt = async (...args: Parameters<typeof sendPrompt>) => {
    if (!options.withPrompts) throw new AgyAcpBridgeError("No prompt sent", STOPPED, 503);
    if (prompts >= limit) {
      throw new AgyAcpBridgeError("Prompt limit reached", "live_check_prompt_limit", 503);
    }
    prompts += 1;
    return sendPrompt(...args);
  };

  const report = (name: string, problem: string | null) => {
    if (problem) failures += 1;
    print(`${problem ? "FAIL" : "ok  "} ${name}${problem ? `: ${problem}` : ""}`);
  };

  const chat = async (conversationId: string, messages: JsonRecord[], toolName?: string) => {
    const response = await runtime.chat({
      scope: { ownerId: "live-check", connectionId: "live-check", conversationId },
      model: MODEL,
      stream: false,
      signal: AbortSignal.timeout(120_000),
      body: toolName ? { messages, tools: [tool(toolName)] } : { messages },
    });
    const body = (await response.json()) as JsonRecord;
    const code = (body.error as JsonRecord | undefined)?.code;
    if (code === "agy_acp_login_required") {
      throw new AgyAcpBridgeError("agy has no usable login", code, 503);
    }
    const choice = (body.choices as JsonRecord[] | undefined)?.[0];
    const message = (choice?.message ?? {}) as { content?: string; tool_calls?: ToolCall[] };
    return { status: response.status, code: code ? String(code) : null, message };
  };

  /** One request, with its tool round trip when prompts are allowed. Returns the problem, if any. */
  const turn = async (conversationId: string, toolName?: string): Promise<string | null> => {
    const text = toolName ? useTool(toolName) : "Answer with only the word TITLE.";
    // Different text each time, as in a real conversation: the same request twice is refused.
    const messages: JsonRecord[] = [
      { role: "user", content: `${text} (${randomUUID().slice(0, 8)})` },
    ];
    let reply = await chat(conversationId, messages, toolName);
    if (!options.withPrompts) {
      return reply.code === STOPPED ? null : `${reply.status} ${reply.code}`;
    }
    const word = `code-${randomUUID().slice(0, 8)}`;
    let called = false;
    for (let leg = 1; reply.status === 200 && reply.message.tool_calls?.length; leg += 1) {
      const calls = reply.message.tool_calls;
      if (!toolName) return "got a tool call without having tools";
      if (calls.some((call) => call.function.name !== toolName)) {
        return "got a call for another request's tool";
      }
      if (leg > MAX_LEGS) return "kept calling the tool";
      called = true;
      messages.push(
        { role: "assistant", content: reply.message.content ?? "", tool_calls: calls },
        ...calls.map((call) => ({ role: "tool", tool_call_id: call.id, content: word }))
      );
      reply = await chat(conversationId, messages, toolName);
    }
    if (reply.status !== 200) return `${reply.status} ${reply.code}`;
    if (!toolName) return null;
    if (!called) return "answered without calling the tool (not a result, repeat)";
    return reply.message.content?.includes(word) ? null : "answer lacks the tool's code word";
  };

  try {
    // Signs in once. Without a usable login it ends here, before any request.
    await supervisor.start();
    const sequence = randomUUID();
    for (const [index, name] of ["read_alpha", "read_beta", "read_alpha", "read_beta"].entries()) {
      report(`request ${index + 1} in one conversation, tool ${name}`, await turn(sequence, name));
    }
    for (const mainFirst of [true, false]) {
      const conversation = randomUUID();
      const main = () => turn(conversation, "read_alpha");
      const title = () => turn(conversation);
      const first = mainFirst ? main() : title();
      await new Promise((resolve) => setTimeout(resolve, 50));
      const second = mainFirst ? title() : main();
      const results = await Promise.all([first, second]);
      const order = mainFirst ? "main request first" : "title request first";
      report(`two at once, ${order}: main request`, results[mainFirst ? 0 : 1]);
      report(`two at once, ${order}: title request`, results[mainFirst ? 1 : 0]);
    }
    report(
      "one agy process for everything",
      supervisor.generation === 1 ? null : `${supervisor.generation} processes started`
    );
  } finally {
    await runtime.dispose();
  }
  print(`${prompts} prompts sent (limit ${limit}), ${failures} failed`);
  return { failures, prompts };
}

class UsageError extends Error {}

async function main(): Promise<number> {
  const binaryPath = process.env.AGY_BIN;
  if (!binaryPath || !path.isAbsolute(binaryPath))
    throw new UsageError("Set AGY_BIN to agy's full path");
  if (process.env.KUBERNETES_SERVICE_HOST)
    throw new UsageError("Not in a cluster: local testing only");
  process.env.APP_LOG_TO_FILE = "false";
  const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), "agy-live-"));
  try {
    const version = execFileSync(binaryPath, ["--version"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
      env: { HOME: profileDir, PATH: process.env.PATH },
      timeout: 20_000,
    });
    const found = /\d+\.\d+\.\d+/.exec(version)?.[0] ?? "unknown";
    console.log(
      `agy ${found}${found === PRODUCTION_AGY ? "" : `, production has ${PRODUCTION_AGY}`}`
    );
    const withPrompts = process.argv.includes("--with-prompts");
    console.log(withPrompts ? "with prompts" : "no prompts, sessions only");
    const { failures } = await runLiveToolsCheck({ binaryPath, profileDir, withPrompts });
    return failures === 0 ? 0 : 1;
  } finally {
    fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().then(
    (code) => process.exit(code),
    (error: unknown) => {
      // Only our own messages: other errors can quote agy's output.
      const { code } = error as { code?: string };
      const text = error instanceof UsageError ? error.message : (code ?? "unexpected error");
      console.error("check failed:", text);
      process.exit(1);
    }
  );
}
