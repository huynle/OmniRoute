import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

import {
  AgyAcpLogTail,
  agyAcpLogDir,
  parseAgyAcpRetryLine,
  type AgyAcpUpstreamRetry,
} from "./antigravityAgyAcpLog.ts";

const ACP_PROTOCOL_VERSION = 1;
const DEFAULT_STARTUP_TIMEOUT_MS = 60_000;
const DEFAULT_REQUEST_TIMEOUT_MS = 120_000;
const AGY_ACP_AUTH_METHOD = "oauth-personal";

type JsonRecord = Record<string, unknown>;

export type AgyAcpModel = {
  modelId: string;
  name?: string;
};

export type AgyAcpHandshake = {
  protocolVersion: number;
  agentCapabilities: {
    promptCapabilities?: {
      image?: boolean;
      audio?: boolean;
      embeddedContext?: boolean;
    };
    sessionCapabilities?: JsonRecord;
  };
  agentInfo: {
    name?: string;
    version?: string;
  };
};

export type AgyAcpSession = {
  sessionId: string;
  currentModelId: string;
  availableModels: AgyAcpModel[];
};

export type AgyAcpPromptResult = {
  stopReason: string;
  usage: JsonRecord | null;
};

export type AgyAcpSessionOptions = {
  cwd?: string;
  mcpServers?: JsonRecord[];
  systemPromptAppend?: string | null;
};

export type AgyAcpSupervisorOptions = {
  binaryPath: string;
  profileDir: string;
  cwd: string;
  startupTimeoutMs?: number;
  requestTimeoutMs?: number;
  /** Poll interval for agy's own log (silent upstream retries). Tests shorten it. */
  logPollIntervalMs?: number;
};

type PendingRequest = {
  method: string;
  resolve: (result: JsonRecord) => void;
  reject: (error: AgyAcpBridgeError) => void;
  timer: ReturnType<typeof setTimeout>;
};

type UpdateListener = (update: JsonRecord) => void;

export type AgyAcpPermissionToolCall = {
  toolCallId?: string;
  title?: string;
  kind?: string;
  rawInput?: unknown;
};

/** Returns true only for a tool call the active turn recognizes as its own broker call. */
export type AgyAcpPermissionHandler = (
  toolCall: AgyAcpPermissionToolCall
) => boolean | Promise<boolean>;

function asRecord(value: unknown): JsonRecord {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : {};
}

function optionalString(value: unknown): string | undefined {
  return typeof value === "string" && value ? value : undefined;
}

function bridgeError(message: string, code: string, status: number): AgyAcpBridgeError {
  return new AgyAcpBridgeError(message, code, status);
}

function buildChildEnv(profileDir: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {
    HOME: profileDir,
    XDG_CONFIG_HOME: path.join(profileDir, ".config"),
    XDG_DATA_HOME: path.join(profileDir, ".local", "share"),
    XDG_CACHE_HOME: path.join(profileDir, ".cache"),
    PATH: process.env.PATH || "/usr/local/bin:/usr/bin:/bin",
    LANG: process.env.LANG || "C.UTF-8",
  };
  if (process.env.LC_ALL) env.LC_ALL = process.env.LC_ALL;
  if (process.env.TZ) env.TZ = process.env.TZ;
  if (process.env.TMPDIR) env.TMPDIR = process.env.TMPDIR;
  return env;
}

function readHandshake(result: JsonRecord): AgyAcpHandshake {
  const protocolVersion = Number(result.protocolVersion);
  if (protocolVersion !== ACP_PROTOCOL_VERSION) {
    throw bridgeError(
      "Antigravity ACP negotiated an unsupported protocol version",
      "agy_acp_unsupported_protocol",
      502
    );
  }
  const capabilities = asRecord(result.agentCapabilities);
  const promptCapabilities = asRecord(capabilities.promptCapabilities);
  const agentInfo = asRecord(result.agentInfo);
  return {
    protocolVersion,
    agentCapabilities: {
      promptCapabilities: {
        image: typeof promptCapabilities.image === "boolean" ? promptCapabilities.image : undefined,
        audio: typeof promptCapabilities.audio === "boolean" ? promptCapabilities.audio : undefined,
        embeddedContext:
          typeof promptCapabilities.embeddedContext === "boolean"
            ? promptCapabilities.embeddedContext
            : undefined,
      },
      sessionCapabilities: asRecord(capabilities.sessionCapabilities),
    },
    agentInfo: {
      name: optionalString(agentInfo.name),
      version: optionalString(agentInfo.version),
    },
  };
}

function readSession(result: JsonRecord): AgyAcpSession {
  const sessionId = optionalString(result.sessionId);
  if (!sessionId) {
    throw bridgeError(
      "Antigravity ACP did not create a session",
      "agy_acp_missing_session_id",
      502
    );
  }
  const models = asRecord(result.models);
  const availableModels = (Array.isArray(models.availableModels) ? models.availableModels : [])
    .map(asRecord)
    .filter((model) => typeof model.modelId === "string" && model.modelId)
    .map((model) => ({
      modelId: String(model.modelId),
      name: optionalString(model.name),
    }));
  return {
    sessionId,
    currentModelId: optionalString(models.currentModelId) || "",
    availableModels,
  };
}

export class AgyAcpBridgeError extends Error {
  /** Operator-only diagnostics (ACP method, JSON-RPC code, truncated agy text). Never sent to clients. */
  detail?: string;

  constructor(
    message: string,
    readonly code: string,
    readonly status: number
  ) {
    super(message);
    this.name = "AgyAcpBridgeError";
  }
}

/**
 * One long-lived official `agy acp --stdio` child for one authenticated profile.
 *
 * The supervisor owns only ACP transport lifecycle. Conversation ownership and
 * pending client-tool continuations are layered above it.
 */
export class AgyAcpSupervisor {
  private child: ChildProcessWithoutNullStreams | null = null;
  private startPromise: Promise<AgyAcpHandshake> | null = null;
  private handshake: AgyAcpHandshake | null = null;
  private nextRequestId = 1;
  private stdoutBuffer = "";
  private readonly pending = new Map<number, PendingRequest>();
  private readonly updateListeners = new Map<string, UpdateListener>();
  private readonly permissionHandlers = new Map<string, AgyAcpPermissionHandler>();
  private readonly retryListeners = new Set<(retry: AgyAcpUpstreamRetry) => void>();
  private logTail: AgyAcpLogTail | null = null;
  private terminallyDisposed = false;
  private processGeneration = 0;

  constructor(private readonly options: AgyAcpSupervisorOptions) {}

  get generation(): number {
    return this.processGeneration;
  }

  /** agy's silent model-call retries (from its log), for every session of this process. */
  onUpstreamRetry(listener: (retry: AgyAcpUpstreamRetry) => void): () => void {
    this.retryListeners.add(listener);
    return () => {
      this.retryListeners.delete(listener);
    };
  }

  get isRunning(): boolean {
    return this.child !== null && this.handshake !== null;
  }

  start(): Promise<AgyAcpHandshake> {
    if (this.terminallyDisposed) {
      return Promise.reject(
        bridgeError("Antigravity ACP supervisor is shut down", "agy_acp_supervisor_disposed", 503)
      );
    }
    if (this.handshake) return Promise.resolve(this.handshake);
    if (!this.startPromise) {
      this.startPromise = this.spawnAndInitialize().finally(() => {
        this.startPromise = null;
      });
    }
    return this.startPromise;
  }

  private async spawnAndInitialize(): Promise<AgyAcpHandshake> {
    fs.mkdirSync(this.options.profileDir, { recursive: true, mode: 0o700 });
    const args = [
      "acp",
      "--stdio",
      // Telemetry stays as official agy ships it: --disable-telemetry adds
      // datacollection_opt_in=false to agy's Google user agent and drops the usage calls
      // the official CLI makes (operator decision 2026-11-28).
      "--sandbox",
      "--include-default-customizations=false",
      // No --app-data-dir: official agy rejects absolute values ("must not be
      // absolute") and resolves it under its Gemini dir in HOME. Isolation comes
      // from HOME=profileDir in buildChildEnv.
    ];
    const child = spawn(this.options.binaryPath, args, {
      cwd: this.options.cwd,
      env: buildChildEnv(this.options.profileDir),
      stdio: ["pipe", "pipe", "pipe"],
      shell: false,
      windowsHide: true,
    });
    this.child = child;
    this.stdoutBuffer = "";
    this.processGeneration += 1;
    this.startLogTail(child);

    child.stdin.on("error", () => {});
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => this.onStdout(child, chunk));
    child.stderr.resume();
    child.on("error", () => {
      this.handleProcessExit(
        child,
        bridgeError("Antigravity ACP process could not start", "agy_acp_spawn_failed", 503)
      );
    });
    child.on("close", () => {
      this.handleProcessExit(
        child,
        bridgeError("Antigravity ACP process exited unexpectedly", "agy_acp_process_exited", 502)
      );
    });

    try {
      const initialized = await this.request(
        "initialize",
        {
          protocolVersion: ACP_PROTOCOL_VERSION,
          clientCapabilities: {},
          // clientInfo is optional in ACP and agy forwards it to Google as
          // host_path=<name>/<version>; omitting it reports host_path=unknown/unknown.
        },
        this.options.startupTimeoutMs ?? DEFAULT_STARTUP_TIMEOUT_MS,
        "agy_acp_startup_timeout"
      );
      const handshake = readHandshake(initialized);
      await this.authenticate(initialized);
      if (this.child !== child) {
        throw bridgeError(
          "Antigravity ACP process exited during startup",
          "agy_acp_process_exited",
          502
        );
      }
      this.handshake = handshake;
      return handshake;
    } catch (error) {
      this.stopChild(child);
      throw error;
    }
  }

  /**
   * Select the official Google login that `agy acp --login` stored for this
   * profile. Without this, every session fails with "Authentication required".
   * The browser sign-in itself is an operator action, never done here.
   */
  private async authenticate(initialized: JsonRecord): Promise<void> {
    const methods = (Array.isArray(initialized.authMethods) ? initialized.authMethods : [])
      .map(asRecord)
      .map((method) => optionalString(method.id));
    if (!methods.includes(AGY_ACP_AUTH_METHOD)) return;
    try {
      await this.request(
        "authenticate",
        { methodId: AGY_ACP_AUTH_METHOD },
        this.options.startupTimeoutMs ?? DEFAULT_STARTUP_TIMEOUT_MS,
        "agy_acp_startup_timeout"
      );
    } catch (error) {
      if (error instanceof AgyAcpBridgeError && error.code === "agy_acp_rpc_error") {
        throw bridgeError(
          "Antigravity ACP needs an operator login for this connection",
          "agy_acp_login_required",
          503
        );
      }
      throw error;
    }
  }

  async createSession(options: AgyAcpSessionOptions = {}): Promise<AgyAcpSession> {
    await this.start();
    const result = await this.request("session/new", this.buildSessionParams(options));
    return readSession(result);
  }

  async loadSession(sessionId: string, options: AgyAcpSessionOptions = {}): Promise<AgyAcpSession> {
    await this.start();
    const result = await this.request("session/load", {
      sessionId,
      ...this.buildSessionParams(options),
    });
    return readSession(result);
  }

  private buildSessionParams(options: AgyAcpSessionOptions): JsonRecord {
    return {
      cwd: options.cwd || this.options.cwd,
      mcpServers: options.mcpServers || [],
      ...(options.systemPromptAppend
        ? {
            _meta: {
              antigravity: {
                systemPrompt: { append: options.systemPromptAppend },
              },
            },
          }
        : {}),
    };
  }

  async setModel(sessionId: string, modelId: string): Promise<void> {
    await this.start();
    await this.request("session/set_model", { sessionId, modelId });
  }

  async prompt(
    sessionId: string,
    prompt: JsonRecord[],
    options: {
      signal?: AbortSignal | null;
      onUpdate?: UpdateListener;
      onPermission?: AgyAcpPermissionHandler;
      timeoutMs?: number;
    } = {}
  ): Promise<AgyAcpPromptResult> {
    await this.start();
    if (options.signal?.aborted) {
      throw bridgeError("Antigravity ACP request was cancelled", "agy_acp_cancelled", 499);
    }

    if (options.onUpdate) this.updateListeners.set(sessionId, options.onUpdate);
    if (options.onPermission) this.permissionHandlers.set(sessionId, options.onPermission);
    let rejectAbort: (error: AgyAcpBridgeError) => void = () => {};
    const aborted = new Promise<never>((_, reject) => {
      rejectAbort = reject;
    });
    aborted.catch(() => {});
    const onAbort = () => {
      this.notify("session/cancel", { sessionId });
      rejectAbort(bridgeError("Antigravity ACP request was cancelled", "agy_acp_cancelled", 499));
    };
    options.signal?.addEventListener("abort", onAbort, { once: true });

    try {
      const result = await Promise.race([
        this.request(
          "session/prompt",
          { sessionId, prompt },
          options.timeoutMs ?? this.options.requestTimeoutMs
        ),
        aborted,
      ]);
      return {
        stopReason: optionalString(result.stopReason) || "",
        usage: result.usage ? asRecord(result.usage) : null,
      };
    } finally {
      options.signal?.removeEventListener("abort", onAbort);
      if (options.onUpdate) this.updateListeners.delete(sessionId);
      if (options.onPermission) this.permissionHandlers.delete(sessionId);
    }
  }

  private request(
    method: string,
    params: JsonRecord,
    timeoutMs = this.options.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
    timeoutCode = "agy_acp_timeout"
  ): Promise<JsonRecord> {
    const child = this.child;
    if (!child) {
      return Promise.reject(
        bridgeError("Antigravity ACP process is not running", "agy_acp_process_unavailable", 503)
      );
    }
    const id = this.nextRequestId++;
    return new Promise<JsonRecord>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(bridgeError("Antigravity ACP request timed out", timeoutCode, 504));
      }, timeoutMs);
      timer.unref?.();
      this.pending.set(id, { method, resolve, reject, timer });
      this.write(child, { jsonrpc: "2.0", id, method, params });
    });
  }

  private notify(method: string, params: JsonRecord): void {
    if (this.child) {
      this.write(this.child, { jsonrpc: "2.0", method, params });
    }
  }

  private write(child: ChildProcessWithoutNullStreams, message: JsonRecord): void {
    try {
      child.stdin.write(`${JSON.stringify(message)}\n`);
    } catch {
      this.handleProcessExit(
        child,
        bridgeError("Antigravity ACP process is unavailable", "agy_acp_process_exited", 502)
      );
    }
  }

  private onStdout(child: ChildProcessWithoutNullStreams, chunk: string): void {
    if (this.child !== child) return;
    this.stdoutBuffer += chunk;
    let newline = this.stdoutBuffer.indexOf("\n");
    while (newline >= 0) {
      const line = this.stdoutBuffer.slice(0, newline).trim();
      this.stdoutBuffer = this.stdoutBuffer.slice(newline + 1);
      if (line) this.onMessage(child, line);
      newline = this.stdoutBuffer.indexOf("\n");
    }
  }

  private onMessage(child: ChildProcessWithoutNullStreams, line: string): void {
    if (this.child !== child) return;
    let message: JsonRecord;
    try {
      message = asRecord(JSON.parse(line));
    } catch {
      this.handleProcessExit(
        child,
        bridgeError(
          "Antigravity ACP emitted an invalid protocol frame",
          "agy_acp_invalid_frame",
          502
        )
      );
      return;
    }

    const method = optionalString(message.method);
    const id = message.id;
    if (method && id !== undefined && id !== null) {
      void this.answerAgentRequest(child, id, method, asRecord(message.params));
      return;
    }
    if (method === "session/update") {
      const params = asRecord(message.params);
      const sessionId = optionalString(params.sessionId);
      if (sessionId) this.updateListeners.get(sessionId)?.(asRecord(params.update));
      return;
    }
    if (typeof id !== "number") return;
    const pending = this.pending.get(id);
    if (!pending) return;
    this.pending.delete(id);
    clearTimeout(pending.timer);
    if (message.error) {
      const rpc = asRecord(message.error);
      const error = bridgeError("Antigravity ACP request failed", "agy_acp_rpc_error", 502);
      error.detail = `${pending.method} code=${String(rpc.code)} ${String(rpc.message ?? "").slice(0, 300)}`;
      pending.reject(error);
      return;
    }
    pending.resolve(asRecord(message.result));
  }

  private async answerAgentRequest(
    child: ChildProcessWithoutNullStreams,
    id: unknown,
    method: string,
    params: JsonRecord
  ): Promise<void> {
    if (method === "session/request_permission") {
      const outcome = await this.decidePermission(params);
      if (this.child === child) this.write(child, { jsonrpc: "2.0", id, result: { outcome } });
      return;
    }
    this.write(child, {
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: "Method not supported" },
    });
  }

  /**
   * Deny by default. Approval is single-use (`allow_once`) and only when the
   * session's active turn recognizes the exact tool call; `allow_always` is
   * never selected so a later, unrecognized call cannot inherit approval.
   */
  private async decidePermission(params: JsonRecord): Promise<JsonRecord> {
    const options = (Array.isArray(params.options) ? params.options : []).map(asRecord);
    const pick = (kind: string) =>
      optionalString(options.find((option) => option.kind === kind)?.optionId);
    const reject = pick("reject_once");
    const denied = reject ? { outcome: "selected", optionId: reject } : { outcome: "cancelled" };

    const sessionId = optionalString(params.sessionId);
    const handler = sessionId ? this.permissionHandlers.get(sessionId) : undefined;
    const allow = pick("allow_once");
    if (!handler || !allow) return denied;
    const toolCall = asRecord(params.toolCall);
    try {
      const approved = await handler({
        toolCallId: optionalString(toolCall.toolCallId),
        title: optionalString(toolCall.title),
        kind: optionalString(toolCall.kind),
        rawInput: toolCall.rawInput,
      });
      return approved === true ? { outcome: "selected", optionId: allow } : denied;
    } catch {
      return denied;
    }
  }

  private startLogTail(child: ChildProcessWithoutNullStreams): void {
    this.logTail?.stop();
    this.logTail = null;
    if (!child.pid) return;
    const tail = new AgyAcpLogTail({
      dir: agyAcpLogDir(this.options.profileDir),
      pid: child.pid,
      intervalMs: this.options.logPollIntervalMs,
      onLine: (line) => {
        if (this.child !== child) return;
        const retry = parseAgyAcpRetryLine(line);
        if (!retry) return;
        for (const listener of [...this.retryListeners]) {
          try {
            listener(retry);
          } catch {
            // A listener's failure must not stop the others or the tail.
          }
        }
      },
    });
    this.logTail = tail;
    tail.start();
  }

  private stopLogTail(child: ChildProcessWithoutNullStreams): void {
    if (this.child !== child) return;
    this.logTail?.stop();
    this.logTail = null;
  }

  private handleProcessExit(child: ChildProcessWithoutNullStreams, error: AgyAcpBridgeError): void {
    if (this.child !== child) return;
    this.stopLogTail(child);
    this.child = null;
    this.handshake = null;
    this.stdoutBuffer = "";
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
    this.updateListeners.clear();
    this.permissionHandlers.clear();
  }

  private stopChild(child: ChildProcessWithoutNullStreams): void {
    this.stopLogTail(child);
    if (this.child === child) {
      this.child = null;
      this.handshake = null;
    }
    if (!child.killed) child.kill("SIGTERM");
  }

  dispose(): void {
    if (this.terminallyDisposed) return;
    this.terminallyDisposed = true;
    const child = this.child;
    const error = bridgeError(
      "Antigravity ACP supervisor is shut down",
      "agy_acp_supervisor_disposed",
      503
    );
    if (child) this.handleProcessExit(child, error);
    if (child && !child.killed) child.kill("SIGTERM");
  }
}
