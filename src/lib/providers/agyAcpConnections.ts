import fs from "node:fs";
import path from "node:path";

import { resolveDataDir } from "@/lib/dataPaths";
import { createProviderConnection, getProviderConnectionById } from "@/lib/db/providers";
import {
  AGY_ACP_TRANSPORT,
  agyAcpProfileDir,
  isAgyAcpTransport,
  resolveAgyAcpTransportConfig,
} from "@omniroute/open-sse/services/antigravityAgyAcpTransport.ts";
import { AgyAcpBridgeError } from "@omniroute/open-sse/services/antigravityAgyAcpSupervisor.ts";

/**
 * Where official agy (Linux) stores the Google login it obtains via
 * `agy acp --login` under HOME=<profile>. Only its existence is checked.
 */
const AGY_TOKEN_FILE = path.join(".gemini", "antigravity-cli", "antigravity-oauth-token");

export type AgyAcpConnectionStatus = {
  id: string;
  name: string | null;
  transport: typeof AGY_ACP_TRANSPORT;
  profileDir: string;
  binaryConfigured: boolean;
  binaryError: string | null;
  /** True when the profile holds an agy login. Always false until an operator logs in. */
  loggedIn: boolean;
  /** Run as the OmniRoute user, inside its container, to complete the Google sign-in. */
  loginCommand: string | null;
};

function describe(connection: Record<string, unknown>): AgyAcpConnectionStatus {
  const id = String(connection.id);
  const profileDir = agyAcpProfileDir(path.join(resolveDataDir(), "agy-acp"), id);
  let binaryPath: string | null = null;
  let binaryError: string | null = null;
  try {
    binaryPath = resolveAgyAcpTransportConfig().binaryPath;
  } catch (error) {
    binaryError = error instanceof AgyAcpBridgeError ? error.code : "agy_acp_binary_missing";
  }
  return {
    id,
    name: typeof connection.name === "string" ? connection.name : null,
    transport: AGY_ACP_TRANSPORT,
    profileDir,
    binaryConfigured: binaryPath !== null,
    binaryError,
    loggedIn: fs.existsSync(path.join(profileDir, AGY_TOKEN_FILE)),
    loginCommand: binaryPath ? `env HOME=${profileDir} ${binaryPath} acp --login` : null,
  };
}

/** Create an Antigravity connection on the official agy ACP transport. Stores no credentials. */
export async function createAgyAcpConnection(input: {
  name: string;
}): Promise<AgyAcpConnectionStatus> {
  const connection = (await createProviderConnection({
    provider: "antigravity",
    authType: "oauth",
    name: input.name,
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: AGY_ACP_TRANSPORT },
  })) as Record<string, unknown>;
  const status = describe(connection);
  fs.mkdirSync(path.join(status.profileDir, "workspace"), { recursive: true, mode: 0o700 });
  return status;
}

/** Status of an agy-acp connection; null for unknown or non-agy-acp connections. */
export async function getAgyAcpConnectionStatus(
  id: string
): Promise<AgyAcpConnectionStatus | null> {
  const connection = (await getProviderConnectionById(id)) as Record<string, unknown> | null;
  if (
    !connection ||
    connection.provider !== "antigravity" ||
    !isAgyAcpTransport(connection.providerSpecificData)
  ) {
    return null;
  }
  return describe(connection);
}
