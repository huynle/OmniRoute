import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const root = fs.mkdtempSync(path.join(os.tmpdir(), "omniroute-agy-acp-api-"));
process.env.DATA_DIR = path.join(root, "data");
fs.mkdirSync(process.env.DATA_DIR, { recursive: true });
process.env.DISABLE_SQLITE_AUTO_BACKUP = "true";
const previousBinary = process.env.OMNIROUTE_AGY_ACP_BINARY;

const core = await import("../../src/lib/db/core.ts");
const providers = await import("../../src/lib/db/providers.ts");
const createRoute = await import("../../src/app/api/providers/agy-acp/route.ts");
const statusRoute = await import("../../src/app/api/providers/agy-acp/[id]/route.ts");
const { classifyRoute } = await import("../../src/server/authz/classify.ts");
const { agyAcpProfileDir } = await import("../../open-sse/services/antigravityAgyAcpTransport.ts");

test.after(() => {
  if (previousBinary === undefined) delete process.env.OMNIROUTE_AGY_ACP_BINARY;
  else process.env.OMNIROUTE_AGY_ACP_BINARY = previousBinary;
  core.resetDbInstance();
  fs.rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
});

function post(body: unknown) {
  return createRoute.POST(
    new Request("http://localhost/api/providers/agy-acp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    })
  );
}

function get(id: string) {
  return statusRoute.GET(new Request(`http://localhost/api/providers/agy-acp/${id}`), {
    params: Promise.resolve({ id }),
  });
}

test("the agy-acp routes are management routes", () => {
  assert.equal(classifyRoute("/api/providers/agy-acp", "POST").routeClass, "MANAGEMENT");
  assert.equal(classifyRoute("/api/providers/agy-acp/abc", "GET").routeClass, "MANAGEMENT");
});

test("creates an Antigravity connection on the agy-acp transport without any OAuth token", async () => {
  const binary = path.join(root, "agy");
  fs.writeFileSync(binary, "#!/bin/sh\n", { mode: 0o755 });
  process.env.OMNIROUTE_AGY_ACP_BINARY = binary;

  const response = await post({ name: "agy canary" });
  assert.equal(response.status, 201);
  const created = (await response.json()) as Record<string, unknown>;
  const id = String(created.id);

  const row = (await providers.getProviderConnectionById(id)) as Record<string, unknown>;
  assert.equal(row.provider, "antigravity");
  assert.deepEqual(row.providerSpecificData, { transport: "agy-acp" });
  assert.ok(!row.accessToken && !row.refreshToken && !row.apiKey);

  const profileDir = agyAcpProfileDir(path.join(process.env.DATA_DIR!, "agy-acp"), id);
  assert.equal(created.profileDir, profileDir);
  assert.equal(created.loginCommand, `env HOME=${profileDir} ${binary} acp --login`);
  assert.equal(created.loggedIn, false);
});

test("rejects an invalid create request", async () => {
  assert.equal((await post({ name: "" })).status, 400);
  assert.equal((await post({ name: "x".repeat(201) })).status, 400);
  assert.equal((await post({ name: "ok", extra: true })).status, 400);
});

test("reports login state from the profile without reading the token", async () => {
  const created = (await (await post({ name: "status check" })).json()) as Record<string, string>;
  const before = (await (await get(created.id)).json()) as Record<string, unknown>;
  assert.equal(before.loggedIn, false);
  assert.equal(before.binaryConfigured, true);

  const tokenFile = path.join(
    created.profileDir,
    ".gemini",
    "antigravity-cli",
    "antigravity-oauth-token"
  );
  fs.mkdirSync(path.dirname(tokenFile), { recursive: true });
  fs.writeFileSync(tokenFile, "secret-token-value", { mode: 0o600 });

  const response = await get(created.id);
  const after = (await response.json()) as Record<string, unknown>;
  assert.equal(after.loggedIn, true);
  assert.doesNotMatch(JSON.stringify(after), /secret-token-value/);
  assert.equal(response.headers.get("Cache-Control"), "no-store");
});

test("reports an unconfigured binary instead of failing", async () => {
  delete process.env.OMNIROUTE_AGY_ACP_BINARY;
  const created = (await (await post({ name: "no binary" })).json()) as Record<string, unknown>;
  assert.equal(created.binaryConfigured, false);
  assert.equal(created.binaryError, "agy_acp_binary_not_configured");
  assert.equal(created.loginCommand, null);
});

test("refuses status for unknown or non-agy-acp connections", async () => {
  assert.equal((await get("missing-id")).status, 404);
  const direct = (await providers.createProviderConnection({
    provider: "antigravity",
    authType: "oauth",
    name: "direct",
    isActive: true,
  })) as { id: string };
  assert.equal((await get(direct.id)).status, 404);
});
