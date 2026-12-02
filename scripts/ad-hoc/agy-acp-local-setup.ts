/**
 * Local-test helper for the opt-in Antigravity `agy-acp` transport.
 *
 * Creates (or reuses) one Antigravity connection with
 * providerSpecificData.transport = "agy-acp" in the database under DATA_DIR,
 * confirms OmniRoute's credential selector picks it, and prints the agy profile
 * directory that connection will use. It never starts agy and never stores
 * Google credentials: agy owns its own login.
 *
 * Usage:
 *   DATA_DIR=/path/to/isolated/data node --import tsx/esm scripts/ad-hoc/agy-acp-local-setup.ts
 */
import path from "node:path";

const CONNECTION_NAME = "agy-acp local canary";

async function main(): Promise<void> {
  const dataDir = process.env.DATA_DIR;
  if (!dataDir || !path.isAbsolute(dataDir)) {
    throw new Error("Set DATA_DIR to an absolute, isolated directory before running this script");
  }
  const { createProviderConnection, getProviderConnections, updateProviderConnection } =
    await import("../../src/lib/db/providers.ts");
  const { getProviderCredentials } = await import("../../src/sse/services/auth.ts");
  const { agyAcpProfileDir } =
    await import("../../open-sse/services/antigravityAgyAcpTransport.ts");

  const existing = (await getProviderConnections({ provider: "antigravity" })) as Array<
    Record<string, unknown>
  >;
  let connection = existing.find((row) => row.name === CONNECTION_NAME);
  if (!connection) {
    connection = (await createProviderConnection({
      provider: "antigravity",
      authType: "oauth",
      name: CONNECTION_NAME,
      isActive: true,
      testStatus: "active",
      priority: 1,
      providerSpecificData: { transport: "agy-acp" },
    })) as Record<string, unknown>;
  }

  // A server run before the health-sweep exemption may have condemned the row.
  await updateProviderConnection(String(connection.id), {
    isActive: true,
    testStatus: "active",
    lastError: null,
    errorCode: null,
    lastErrorType: null,
    lastErrorSource: null,
  });

  const selected = (await getProviderCredentials("antigravity")) as Record<string, unknown> | null;
  const connectionId = String(connection.id);
  console.log(
    JSON.stringify(
      {
        connectionId,
        selectedConnectionId: selected?.connectionId ?? null,
        selectedTransport:
          (selected?.providerSpecificData as Record<string, unknown> | undefined)?.transport ??
          null,
        agyProfileDir: agyAcpProfileDir(path.join(dataDir, "agy-acp"), connectionId),
      },
      null,
      2
    )
  );
}

main().then(
  () => process.exit(0),
  (error: unknown) => {
    console.error(error instanceof Error ? error.message : String(error));
    process.exit(1);
  }
);
