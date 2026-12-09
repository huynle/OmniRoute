import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs";
import path from "node:path";

import { resolveDataDir } from "@/lib/dataPaths";

import type { AgyAcpConnectionRuntime as RuntimeType } from "./antigravityAgyAcpRuntime.ts";
import { AgyAcpBridgeError } from "./antigravityAgyAcpSupervisor.ts";

export { AGY_ACP_TRANSPORT, isAgyAcpTransport } from "./antigravityAgyAcpTransportFlag.ts";

type JsonRecord = Record<string, unknown>;

export const AGY_ACP_BINARY_ENV = "OMNIROUTE_AGY_ACP_BINARY";

export type AgyAcpTransportConfig = {
  binaryPath: string;
  dataDir: string;
};

/**
 * The executable comes only from the operator's environment, never from a
 * connection row: a DB-writable field must not be able to choose a binary.
 */
export function resolveAgyAcpTransportConfig(
  env: NodeJS.ProcessEnv = process.env
): AgyAcpTransportConfig {
  const binaryPath = env[AGY_ACP_BINARY_ENV]?.trim();
  if (!binaryPath || !path.isAbsolute(binaryPath)) {
    throw new AgyAcpBridgeError(
      "Antigravity ACP transport is not configured on this server",
      "agy_acp_binary_not_configured",
      503
    );
  }
  let executable = false;
  try {
    fs.accessSync(binaryPath, fs.constants.X_OK);
    executable = fs.statSync(binaryPath).isFile();
  } catch {
    executable = false;
  }
  if (!executable) {
    throw new AgyAcpBridgeError(
      "Antigravity ACP binary is missing or not executable",
      "agy_acp_binary_missing",
      503
    );
  }
  return { binaryPath, dataDir: path.join(resolveDataDir(), "agy-acp") };
}

/** Profile directory names never contain the raw connection id. */
export function agyAcpProfileDir(dataDir: string, connectionId: string): string {
  const digest = createHash("sha256").update(connectionId).digest("hex").slice(0, 32);
  return path.join(dataDir, digest);
}

const runtimes = new Map<string, Promise<RuntimeType>>();
let exitHookInstalled = false;

function installExitHook(): void {
  if (exitHookInstalled) return;
  exitHookInstalled = true;
  process.once("exit", () => {
    for (const pending of runtimes.values()) {
      void pending.then((runtime) => runtime.supervisor.dispose()).catch(() => {});
    }
  });
}

export async function getAgyAcpRuntime(connectionId: string): Promise<RuntimeType> {
  const config = resolveAgyAcpTransportConfig();
  const key = `${connectionId}\u0000${config.binaryPath}`;
  let pending = runtimes.get(key);
  if (!pending) {
    pending = import("./antigravityAgyAcpRuntime.ts").then(({ AgyAcpConnectionRuntime }) => {
      const profileDir = agyAcpProfileDir(config.dataDir, connectionId);
      const workspace = path.join(profileDir, "workspace");
      fs.mkdirSync(workspace, { recursive: true, mode: 0o700 });
      return new AgyAcpConnectionRuntime({
        binaryPath: config.binaryPath,
        profileDir,
        cwd: workspace,
      });
    });
    pending.catch(() => runtimes.delete(key));
    runtimes.set(key, pending);
    installExitHook();
  }
  return pending;
}

export async function disposeAgyAcpRuntimes(): Promise<void> {
  const all = [...runtimes.values()];
  runtimes.clear();
  await Promise.all(
    all.map((pending) =>
      pending.then(
        (runtime) => runtime.dispose(),
        () => {}
      )
    )
  );
}

export type AgyAcpExecuteInput = {
  model: string;
  body: unknown;
  stream: boolean;
  signal?: AbortSignal | null;
  credentials: { connectionId?: string | null } & JsonRecord;
  conversation?: { ownerId: string | null; conversationId: string | null } | null;
};

/** Executor entry point for an `agy-acp` Antigravity connection. */
export async function executeAgyAcpTransport(input: AgyAcpExecuteInput) {
  const connectionId =
    typeof input.credentials.connectionId === "string" ? input.credentials.connectionId : "";
  const body =
    input.body && typeof input.body === "object" && !Array.isArray(input.body)
      ? (input.body as JsonRecord)
      : {};
  // chatCore reads `transformedBody` as the body sent upstream: usage estimation and the
  // provider-usage plausibility check both size the prompt from it. agy receives this whole
  // (already compressed) OpenAI body, so report it rather than a `{ model }` stub, which
  // made every estimate tools-only and clobbered real agy usage as implausible.
  const meta = {
    url: "agy-acp://stdio",
    headers: {},
    transformedBody: { ...body, model: input.model },
  };
  let response: Response;
  try {
    if (!connectionId) {
      throw new AgyAcpBridgeError(
        "Antigravity ACP needs a saved connection",
        "agy_acp_missing_connection",
        503
      );
    }
    const runtime = await getAgyAcpRuntime(connectionId);
    response = await runtime.chat({
      scope: {
        ownerId: input.conversation?.ownerId || "anonymous",
        connectionId,
        // Without conversation tracking each request is its own conversation:
        // history is re-seeded and tool continuations cannot resume.
        conversationId: input.conversation?.conversationId || `ephemeral-${randomUUID()}`,
      },
      model: input.model,
      body,
      stream: input.stream,
      signal: input.signal,
    });
  } catch (error) {
    const { agyAcpErrorResponse } = await import("./antigravityAgyAcpRuntime.ts");
    response = agyAcpErrorResponse(
      error instanceof AgyAcpBridgeError
        ? error
        : new AgyAcpBridgeError("Antigravity ACP request failed", "agy_acp_turn_failed", 502)
    );
  }
  return { response, ...meta };
}
