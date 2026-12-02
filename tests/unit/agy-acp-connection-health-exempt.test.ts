import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const TEST_DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-health-"));
process.env.DATA_DIR = TEST_DATA_DIR;
process.env.DISABLE_SQLITE_AUTO_BACKUP = "true";
process.env.OMNIROUTE_DISABLE_CREDENTIAL_HEALTH_CHECK = "true";

const originalFetch = globalThis.fetch;
const core = await import("../../src/lib/db/core.ts");
const providers = await import("../../src/lib/db/providers.ts");
const { testSingleConnection } = await import("../../src/app/api/providers/[id]/test/route.ts");
const tokenHealthCheck = await import("../../src/lib/tokenHealthCheck.ts");
const credentialHealthScheduler = await import("../../src/lib/credentialHealth/scheduler.ts");

tokenHealthCheck.stopTokenHealthCheck();

test.after(() => {
  credentialHealthScheduler.stopCredentialHealthCheck();
  globalThis.fetch = originalFetch;
  core.resetDbInstance();
  fs.rmSync(TEST_DATA_DIR, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
});

async function createAgyAcpConnection(): Promise<string> {
  const connection = (await providers.createProviderConnection({
    provider: "antigravity",
    authType: "oauth",
    name: "agy-acp health exempt",
    isActive: true,
    testStatus: "active",
    providerSpecificData: { transport: "agy-acp" },
  })) as { id: string };
  return connection.id;
}

test("connection tests skip agy-acp connections without any upstream call or state change", async () => {
  let fetchCalls = 0;
  globalThis.fetch = (async () => {
    fetchCalls += 1;
    return new Response("unexpected", { status: 500 });
  }) as typeof fetch;
  const id = await createAgyAcpConnection();

  const result = await testSingleConnection(id);

  assert.equal(result.skipped, true);
  assert.equal((result.diagnosis as { code?: string }).code, "unsupported");
  assert.equal(fetchCalls, 0);
  const after = (await providers.getProviderConnectionById(id)) as { testStatus?: string };
  assert.equal(after.testStatus, "active");
});

test("the token health sweep never condemns an agy-acp connection for lacking OAuth tokens", async () => {
  const id = await createAgyAcpConnection();
  const before = await providers.getProviderConnectionById(id);

  await tokenHealthCheck.checkConnection(before);

  const after = (await providers.getProviderConnectionById(id)) as {
    testStatus?: string;
    errorCode?: string | null;
  };
  assert.equal(after.testStatus, "active");
  assert.ok(!after.errorCode);
});
